use crate::cli::{Cli, FaberCliTarget};
use clap::{CommandFactory, Parser};

#[test]
fn cli_long_help_includes_llm_guidance_and_output_contract() {
    let help = Cli::command().render_long_help().to_string();

    assert!(help.contains("LLM Guidance"));
    assert!(help.contains("Output contract"));
    assert!(help.contains("faber init"));
    assert!(help.contains("faber explain"));
    assert!(help.contains("faber library check"));
    assert!(help.contains("faber test --json"));
    assert!(help.contains("clif-jit"));
    assert!(
        !help.contains("Root parser for the"),
        "internal Rust docstring must not leak into faber --help:\n{help}"
    );
    assert!(
        !help.contains("it never compiles"),
        "stale interpreter-only claim must not appear in faber --help:\n{help}"
    );
    assert!(
        !help.contains("faber test . --device interpreter"),
        "refused test interpreter command must not appear in faber --help:\n{help}"
    );
}

#[test]
fn cli_help_opens_with_an_llm_getting_started_step_that_names_real_commands() {
    let help = Cli::command().render_long_help().to_string();
    let start = help
        .find("New to Faber?")
        .expect("faber --help carries a getting-started step");
    let first_group = help.find("Package & Execution:").expect("command groups");
    let guidance = help.find("LLM Guidance:").expect("LLM Guidance section");
    assert!(
        start < first_group,
        "getting-started step must precede the command list:\n{help}"
    );
    let step = &help[start..first_group];
    let embedded_skills = crate::commands::skills::embedded_skill_names();
    assert!(
        embedded_skills.len() >= 7,
        "expected compact domain skills alongside faber, got: {embedded_skills:?}"
    );
    for skill in &embedded_skills {
        let cmd = format!("faber skill read {skill}");
        assert!(
            step.contains(&cmd),
            "missing embedded skill `{cmd}` in top onboarding block:\n{step}"
        );
        Cli::try_parse_from(["faber", "skill", "read", skill.as_str()])
            .unwrap_or_else(|error| panic!("`{cmd}` must parse: {error}"));
    }

    // Ensure every `faber skill read <name>` listed in the top onboarding block is an embedded skill.
    for line in step.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("faber skill read ") {
            let listed = rest.split_whitespace().next().unwrap_or("");
            assert!(
                embedded_skills.iter().any(|skill| skill == listed),
                "top onboarding block names non-embedded skill `{listed}` (embedded: {embedded_skills:?})"
            );
        }
    }

    for command in [
        "faber doc norma",
        "faber doc norma:<module>",
        "faber explain <term|type|glyph|code>",
        "faber corpus search <words...>",
    ] {
        assert!(step.contains(command), "missing `{command}`:\n{step}");
    }
    assert!(
        help[guidance..].contains("New to Faber?"),
        "LLM Guidance must point back to the getting-started step:\n{help}"
    );
    assert!(
        help[guidance..].contains("faber init ."),
        "LLM Guidance / Common flows must show `faber init .`:\n{help}"
    );
    assert!(
        help[guidance..].contains("faber init hello"),
        "Common flows must show `faber init hello`:\n{help}"
    );
    assert!(
        help[guidance..].contains("faber doc norma:fs"),
        "LLM Guidance / Common flows must show `faber doc norma:fs`:\n{help}"
    );

    // The named commands must parse as written, so the help cannot drift from the CLI.
    for argv in [
        ["faber", "skill", "list"].as_slice(),
        ["faber", "doc", "norma"].as_slice(),
        ["faber", "doc", "norma:fs"].as_slice(),
        ["faber", "explain", "fn"].as_slice(),
        ["faber", "corpus", "search", "string", "split"].as_slice(),
        ["faber", "corpus", "show", "reference/keyword/fn/fn.fab"].as_slice(),
        ["faber", "init", "."].as_slice(),
        ["faber", "init", "hello"].as_slice(),
    ] {
        Cli::try_parse_from(argv).unwrap_or_else(|error| panic!("{argv:?} must parse: {error}"));
    }
}

#[test]
fn cli_debug_group_is_visible_in_root_commands_while_retired_aliases_stay_hidden() {
    let mut command = Cli::command();
    let short_help = command.clone().render_help().to_string();
    let root_help = command.render_long_help().to_string();

    for (label, rendered) in [("short", &short_help), ("long", &root_help)] {
        let visible_commands = rendered.split("LLM Guidance:").next().unwrap_or(rendered);
        assert!(
            visible_commands
                .lines()
                .any(|line| line.split_whitespace().next() == Some("debug")),
            "{label} root help must list `debug` as a root command:\n{visible_commands}"
        );
        for retired in ["lex", "parse", "hir", "air", "mir", "cli-ir"] {
            assert!(
                !visible_commands
                    .lines()
                    .any(|line| line.split_whitespace().next() == Some(retired)),
                "{retired} should not be a root command entry in {label} help:\n{visible_commands}"
            );
            assert!(
                command.find_subcommand(retired).is_none(),
                "retired top-level command `{retired}` must not exist as a root subcommand"
            );
        }
    }
    for retired in [
        "--device interpreter",
        "feature `interpreter`",
        "faber repl",
    ] {
        assert!(
            !root_help.contains(retired),
            "retired guidance {retired}:\n{root_help}"
        );
    }
    assert!(root_help.contains("Developer tools"));
    assert!(
        !root_help.contains("hidden from the main command list"),
        "after-help must not describe `faber debug` as hidden:\n{root_help}"
    );
    assert!(root_help.contains("faber debug"));

    let debug = command
        .find_subcommand_mut("debug")
        .expect("debug subcommand must exist");
    assert!(
        !debug.is_hide_set(),
        "`debug` subcommand must not be marked hidden"
    );
    let debug_help = debug.render_long_help().to_string();
    for subcommand in [
        "lex",
        "parse",
        "hir",
        "air",
        "mir",
        "cli-ir",
        "abi",
        "device-kernels",
    ] {
        assert!(
            debug_help.contains(subcommand),
            "missing {subcommand}: {debug_help}"
        );
    }
}

#[test]
fn cli_parses_debug_and_rejects_retired_top_level_spellings() {
    let debug =
        Cli::try_parse_from(["faber", "debug", "lex", "sample.fab"]).expect("parse debug lex");
    assert!(matches!(
        debug.command,
        Some(crate::cli::Command::Debug(crate::cli::DebugArgs {
            command: crate::cli::DebugCommand::Lex(_)
        }))
    ));

    for retired in [
        "lex",
        "parse",
        "hir",
        "mir",
        "cli-ir",
        "fac-batch-codemod",
        "field-modifier-codemod",
        "range-word-codemod",
        "check-library",
        "verify-library",
    ] {
        assert!(
            Cli::try_parse_from(["faber", retired, "sample.fab"]).is_err(),
            "retired top-level command `{retired}` must be rejected"
        );
    }

    let abi = Cli::try_parse_from(["faber", "debug", "abi", "--format", "rust", "-o", "abi.rs"])
        .expect("parse debug abi");
    assert!(matches!(
        abi.command,
        Some(crate::cli::Command::Debug(crate::cli::DebugArgs {
            command: crate::cli::DebugCommand::Abi(crate::cli::AbiArgs {
                format: crate::cli::AbiFormat::Rust,
                ..
            })
        }))
    ));
}

#[test]
fn cli_root_help_groups_every_visible_subcommand() {
    let command = Cli::command();
    let help = command.clone().render_help().to_string();
    for heading in [
        "Package & Execution:",
        "Source & Reference:",
        "Library & Verification:",
        "Toolchain & Runtime:",
    ] {
        assert!(
            help.contains(heading),
            "root help must contain heading `{heading}`:\n{help}"
        );
    }
    for sub in command.get_subcommands() {
        let name = sub.get_name();
        if sub.is_hide_set() || name == "help" {
            continue;
        }
        assert!(
            help.lines()
                .any(|line| line.trim_start().starts_with(&format!("{name} "))),
            "visible subcommand `{name}` missing from grouped root help:\n{help}"
        );
    }
}

#[test]
fn cli_parses_c_one_liner_without_subcommand() {
    let cli = Cli::try_parse_from(["faber", "-c", "incipit { nota 1 }"]).expect("parse -c");
    assert!(cli.command.is_none());
    let source = cli.eval_source.expect("eval source");
    assert!(source.contains("incipit"));
}

#[test]
fn cli_parses_c_one_liner_forwarded_args_after_double_dash() {
    let cli = Cli::try_parse_from(["faber", "-c", "incipit { nota 1 }", "--", "--flag", "value"])
        .expect("parse -c forwarded args");
    assert!(cli.command.is_none());
    assert_eq!(cli.eval_args, vec!["--flag".to_owned(), "value".to_owned()]);
}

#[test]
fn cli_build_help_preserves_single_input_usage() {
    let mut command = Cli::command();
    let build = command
        .find_subcommand_mut("build")
        .expect("build subcommand");
    let help = build.render_long_help().to_string();

    assert!(help.contains("Usage: faber build [OPTIONS] [PATH]"));
    assert!(!help.contains("Usage: faber build [OPTIONS] <INPUT>..."));
    assert!(
        help.contains("target/faber/clif"),
        "build --help must name the package clif default destination:\n{help}"
    );
}

#[test]
fn cli_parses_repl_subcommand() {
    let cli = Cli::try_parse_from(["faber", "repl"]).expect("parse repl");
    assert!(cli.eval_source.is_none());
    assert!(matches!(cli.command, Some(crate::cli::Command::Repl(_))));
}

#[test]
fn cli_parses_lsp_subcommand() {
    let cli = Cli::try_parse_from(["faber", "lsp"]).expect("parse lsp");
    assert!(cli.eval_source.is_none());
    assert!(matches!(cli.command, Some(crate::cli::Command::Lsp(_))));

    let with_locale =
        Cli::try_parse_from(["faber", "lsp", "--diagnostics-locale", "la"]).expect("parse lsp");
    let Some(crate::cli::Command::Lsp(args)) = with_locale.command else {
        panic!("expected lsp subcommand");
    };
    assert_eq!(args.diagnostics_locale.as_deref(), Some("la"));
}

#[test]
fn cli_parses_mcp_serve_subcommand() {
    let cli = Cli::try_parse_from(["faber", "mcp", "serve"]).expect("parse mcp serve");
    assert!(cli.eval_source.is_none());
    let Some(crate::cli::Command::Mcp(mcp)) = cli.command else {
        panic!("expected mcp subcommand");
    };
    let crate::commands::mcp::McpSubcommand::Serve(serve) = mcp.command;
    assert!(serve.root.is_empty());
    assert!(serve.diagnostics_locale.is_none());

    let with_flags = Cli::try_parse_from([
        "faber",
        "mcp",
        "serve",
        "--root",
        "/tmp/a",
        "--root",
        "/tmp/b",
        "--diagnostics-locale",
        "la",
    ])
    .expect("parse mcp serve flags");
    let Some(crate::cli::Command::Mcp(mcp)) = with_flags.command else {
        panic!("expected mcp subcommand");
    };
    let crate::commands::mcp::McpSubcommand::Serve(serve) = mcp.command;
    assert_eq!(serve.root.len(), 2);
    assert_eq!(serve.diagnostics_locale.as_deref(), Some("la"));
}

#[test]
fn cli_parses_repl_subcommand_with_forwarded_args() {
    let cli = Cli::try_parse_from(["faber", "repl", "--", "--flag", "value"])
        .expect("parse repl forwarded args");
    let Some(crate::cli::Command::Repl(args)) = cli.command else {
        panic!("expected repl subcommand");
    };
    assert_eq!(args.args, vec!["--flag".to_owned(), "value".to_owned()]);
}

#[test]
fn cli_help_describes_interpreter_as_unavailable() {
    let help = Cli::command().render_long_help().to_string();
    assert!(!help.contains("feature `interpreter`"), "{help}");
    assert!(help.contains("fsh -c") && help.contains("fsh -e"), "{help}");

    let mut command = Cli::command();
    let repl = command
        .find_subcommand_mut("repl")
        .expect("repl subcommand");
    let repl_help = repl.render_long_help().to_string();
    assert!(repl_help.contains("no longer available"), "{repl_help}");
    assert!(repl_help.contains("fsh -c"), "{repl_help}");
    assert!(!repl_help.contains("source build"), "{repl_help}");
}

#[test]
fn cli_parses_targets_subcommand() {
    let cli = Cli::try_parse_from(["faber", "targets"]).expect("parse targets");
    assert!(cli.eval_source.is_none());
    assert!(matches!(
        cli.command,
        Some(crate::cli::Command::Targets(
            crate::commands::targets::TargetsArgs { json: false }
        ))
    ));

    let cli_json = Cli::try_parse_from(["faber", "targets", "--json"]).expect("parse targets json");
    assert!(matches!(
        cli_json.command,
        Some(crate::cli::Command::Targets(
            crate::commands::targets::TargetsArgs { json: true }
        ))
    ));
}

#[cfg(feature = "full-targets")]
#[test]
fn targets_table_reports_capability_truth_for_the_default_build() {
    // The full-targets test build compiles every builtin target leaf: `clif`
    // must be reported as available, while external device-runtime plugins live outside `faber`.
    let table = crate::commands::targets::rendered_targets_table()
        .expect("every CLI target maps to a faber feature");
    assert!(
        table.contains("clif available=yes"),
        "clif host lane must be reported as available:\n{table}"
    );
    assert!(
        !table
            .lines()
            .any(|line| line.starts_with("device-runtime ")),
        "device-runtime is an external plugin and must not appear as a compiled row:\n{table}"
    );
}

#[test]
fn cli_parses_test_subcommand_selection_and_harness_flags() {
    let cli = Cli::try_parse_from([
        "faber",
        "test",
        "pkg",
        "smoke",
        "--name",
        "suite_case",
        "--suite",
        "suite/path",
        "--tag",
        "slow",
        "--exact",
        "--nocapture",
        "--include-ignored",
        "--json",
        "--include",
        "math*",
        "--exclude",
        "*edge*",
    ])
    .expect("parse test");
    let Some(crate::cli::Command::Test(args)) = cli.command else {
        panic!("expected test subcommand");
    };
    assert_eq!(args.path, std::path::PathBuf::from("pkg"));
    assert_eq!(args.filter.as_deref(), Some("smoke"));
    assert_eq!(args.name.as_deref(), Some("suite_case"));
    assert_eq!(args.suite, vec!["suite/path".to_owned()]);
    assert_eq!(args.tag, vec!["slow".to_owned()]);
    assert!(args.exact);
    assert!(args.nocapture);
    assert!(args.json);
    assert!(args.include_ignored);
    assert_eq!(args.include, vec!["math*".to_owned()]);
    assert_eq!(args.exclude, vec!["*edge*".to_owned()]);
}

#[test]
fn cli_parses_test_filter_long_flag() {
    let cli = Cli::try_parse_from(["faber", "test", ".", "--filter", "smoke"]).expect("parse");
    let Some(crate::cli::Command::Test(args)) = cli.command else {
        panic!("expected test");
    };
    assert_eq!(args.filter_flag, vec!["smoke".to_owned()]);
    assert!(args.filter.is_none());
}

#[test]
fn cli_rejects_the_removed_fmir_run_subcommand() {
    let error = Cli::try_parse_from([
        "faber",
        "__fmir-run",
        "target/faber-mir/exe/run",
        "--",
        "--flag",
        "value",
    ])
    .expect_err("the hidden fmir runner is gone");
    assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
}

#[test]
fn cli_parses_emit_wgsl_text_target() {
    let cli =
        Cli::try_parse_from(["faber", "emit", "-t", "wgsl-text", "main.fab"]).expect("parse emit");
    let Some(crate::cli::Command::Emit(args)) = cli.command else {
        panic!("expected emit subcommand");
    };
    assert_eq!(args.target, "wgsl-text");
    assert_eq!(args.input, vec!["main.fab"]);
}

#[test]
fn cli_parses_emit_external_target_names() {
    for (name, expected) in [
        ("faber", FaberCliTarget::HirFaber),
        ("metal", FaberCliTarget::MirMetal),
        ("mir", FaberCliTarget::MirDocument),
        ("air", FaberCliTarget::AirDocument),
        ("lir", FaberCliTarget::LirDocument),
    ] {
        let cli = Cli::try_parse_from(["faber", "emit", "-t", name, "main.fab"])
            .unwrap_or_else(|err| panic!("parse emit target {name}: {err}"));
        let Some(crate::cli::Command::Emit(args)) = cli.command else {
            panic!("expected emit subcommand for target {name}");
        };
        // The spelling is preserved verbatim; builtin normalization happens at dispatch.
        assert_eq!(args.target, name, "target spelling {name}");
        assert_eq!(
            clap::ValueEnum::from_str(&args.target, true).ok(),
            Some(expected),
            "builtin normalization for {name}"
        );
    }
}

#[test]
fn cli_parses_emit_kir_document_with_its_target_profile() {
    let cli = Cli::try_parse_from([
        "faber",
        "emit",
        "-t",
        "kir",
        "--kir-target",
        "metal",
        "-o",
        "kernels.kir",
        "main.fab",
    ])
    .expect("parse emit kir");
    let Some(crate::cli::Command::Emit(args)) = cli.command else {
        panic!("expected emit subcommand");
    };
    assert_eq!(args.target, "kir");
    assert_eq!(args.kir_target, Some(crate::cli::KirTargetProfile::Metal));
    assert_eq!(args.output, Some(std::path::PathBuf::from("kernels.kir")));
    assert_eq!(args.input, vec!["main.fab"]);
}

#[test]
fn cli_parses_emit_kir_profile_aliases() {
    for (name, expected) in [
        ("cranelift", crate::cli::KirTargetProfile::Cranelift),
        ("metal", crate::cli::KirTargetProfile::Metal),
        ("nvptx", crate::cli::KirTargetProfile::NvptxSm80),
        ("nvptx-sm80", crate::cli::KirTargetProfile::NvptxSm80),
        ("amdgcn", crate::cli::KirTargetProfile::AmdgcnGfx942),
        ("amdgcn-gfx942", crate::cli::KirTargetProfile::AmdgcnGfx942),
        ("wgsl", crate::cli::KirTargetProfile::Wgsl),
    ] {
        let cli = Cli::try_parse_from([
            "faber",
            "emit",
            "-t",
            "kir",
            "--kir-target",
            name,
            "main.fab",
        ])
        .unwrap_or_else(|err| panic!("parse kir profile {name}: {err}"));
        let Some(crate::cli::Command::Emit(args)) = cli.command else {
            panic!("expected emit subcommand for profile {name}");
        };
        assert_eq!(args.kir_target, Some(expected), "profile {name}");
    }
}

#[test]
fn cli_removed_llvm_text_spellings_dispatch_externally() {
    for spelling in ["llvm-text", "llvm-ir", "llvm"] {
        // Removed spellings are not clap errors anymore: unknown spellings dispatch to the
        // external emitter route; the spelling normalizes to no builtin target.
        let cli = Cli::try_parse_from(["faber", "emit", "--target", spelling, "main.fab"])
            .unwrap_or_else(|err| panic!("parse emit target {spelling}: {err}"));
        let Some(crate::cli::Command::Emit(args)) = cli.command else {
            panic!("expected emit subcommand for target {spelling}");
        };
        assert_eq!(args.target, spelling);
        assert!(
            !crate::commands::emitter_plugin::is_builtin_target(&args.target),
            "{spelling} must not normalize to a builtin target"
        );
    }
}

#[test]
fn cli_parses_debug_lex_subcommand() {
    let lex = Cli::try_parse_from(["faber", "debug", "lex", "main.fab"]).expect("parse debug lex");
    let Some(crate::cli::Command::Debug(crate::cli::DebugArgs {
        command: crate::cli::DebugCommand::Lex(args),
    })) = lex.command
    else {
        panic!("expected debug lex subcommand");
    };
    assert_eq!(args.input, vec!["main.fab"]);
}

#[test]
fn cli_parses_debug_parse_subcommand() {
    let parse =
        Cli::try_parse_from(["faber", "debug", "parse", "main.fab"]).expect("parse debug parse");
    let Some(crate::cli::Command::Debug(crate::cli::DebugArgs {
        command: crate::cli::DebugCommand::Parse(args),
    })) = parse.command
    else {
        panic!("expected debug parse subcommand");
    };
    assert_eq!(args.input, vec!["main.fab"]);
}

#[test]
fn cli_parses_debug_hir_subcommand() {
    let hir = Cli::try_parse_from(["faber", "debug", "hir", "main.fab"]).expect("parse debug hir");
    let Some(crate::cli::Command::Debug(crate::cli::DebugArgs {
        command: crate::cli::DebugCommand::Hir(args),
    })) = hir.command
    else {
        panic!("expected debug hir subcommand");
    };
    assert_eq!(args.input, vec!["main.fab"]);
}

#[test]
fn cli_parses_debug_spaces_numeric_stdin() {
    let parsed = Cli::try_parse_from(["faber", "debug", "spaces", "--numeric", "-"])
        .expect("parse debug spaces");
    let Some(crate::cli::Command::Debug(crate::cli::DebugArgs {
        command: crate::cli::DebugCommand::Spaces(args),
    })) = parsed.command
    else {
        panic!("expected debug spaces subcommand");
    };
    assert_eq!(args.input, "-");
    assert!(args.numeric);
}

#[test]
fn cli_parses_debug_air_subcommand() {
    let air = Cli::try_parse_from(["faber", "debug", "air", "main.fab"]).expect("parse debug air");
    let Some(crate::cli::Command::Debug(crate::cli::DebugArgs {
        command: crate::cli::DebugCommand::Air(args),
    })) = air.command
    else {
        panic!("expected debug air subcommand");
    };
    assert_eq!(args.input.input, vec!["main.fab"]);
}

#[test]
fn cli_parses_debug_mir_subcommand() {
    let mir = Cli::try_parse_from(["faber", "debug", "mir", "main.fab"]).expect("parse debug mir");
    let Some(crate::cli::Command::Debug(crate::cli::DebugArgs {
        command: crate::cli::DebugCommand::Mir(args),
    })) = mir.command
    else {
        panic!("expected debug mir subcommand");
    };
    assert_eq!(args.input.input, vec!["main.fab"]);
}

#[test]
fn cli_parses_debug_cli_ir_subcommand() {
    let cli_ir =
        Cli::try_parse_from(["faber", "debug", "cli-ir", "main.fab"]).expect("parse debug cli-ir");
    let Some(crate::cli::Command::Debug(crate::cli::DebugArgs {
        command: crate::cli::DebugCommand::CliIr(args),
    })) = cli_ir.command
    else {
        panic!("expected debug cli-ir subcommand");
    };
    assert_eq!(args.input, vec!["main.fab"]);
}

#[test]
fn cli_parses_scena_target_for_build() {
    let build = Cli::try_parse_from(["faber", "build", "--target", "scena", "pkg"])
        .expect("parse build scena target");
    let Some(crate::cli::Command::Build(args)) = build.command else {
        panic!("expected build subcommand");
    };
    assert_eq!(args.target.as_deref(), Some("scena"));
    assert_eq!(args.input, "pkg");
}

#[test]
fn cli_run_defaults_to_current_directory() {
    let run = Cli::try_parse_from(["faber", "run"]).expect("parse run defaults");
    let Some(crate::cli::Command::Run(args)) = run.command else {
        panic!("expected run subcommand");
    };
    assert_eq!(args.path, std::path::PathBuf::from("."));
    assert!(args.threads.is_none());
    assert!(!args.diagnostics.deny_warnings);
    assert!(!args.stats);
    assert!(args.stats_file.is_none());
    assert!(args.args.is_empty());
}

#[test]
fn cli_parses_run_stats_sinks_and_rejects_profile_name() {
    let stats = Cli::try_parse_from(["faber", "run", "--stats", "pkg"]).expect("parse --stats");
    let Some(crate::cli::Command::Run(args)) = stats.command else {
        panic!("expected run command");
    };
    assert!(args.stats);
    assert!(args.stats_file.is_none());
    assert!(args.requests_run_stats());
    assert_eq!(args.path, std::path::PathBuf::from("pkg"));

    let stats_file = Cli::try_parse_from(["faber", "run", "--stats-file", "out.json", "pkg"])
        .expect("parse --stats-file");
    let Some(crate::cli::Command::Run(args)) = stats_file.command else {
        panic!("expected run command");
    };
    assert!(!args.stats);
    assert_eq!(args.stats_file, Some(std::path::PathBuf::from("out.json")));
    assert!(args.requests_run_stats());

    let both = Cli::try_parse_from(["faber", "run", "--stats", "--stats-file", "out.json", "pkg"])
        .expect("parse both stats sinks");
    let Some(crate::cli::Command::Run(args)) = both.command else {
        panic!("expected run command");
    };
    assert!(args.stats);
    assert_eq!(args.stats_file, Some(std::path::PathBuf::from("out.json")));
    assert!(args.requests_run_stats());

    let plain = Cli::try_parse_from(["faber", "run", "pkg"]).expect("parse plain run");
    let Some(crate::cli::Command::Run(args)) = plain.command else {
        panic!("expected run command");
    };
    assert!(!args.requests_run_stats());

    let error = Cli::try_parse_from(["faber", "run", "--profile", "debug", "pkg"])
        .expect_err("--profile is not a run stats spelling");
    assert!(error.to_string().contains("--profile"));
}

#[test]
fn run_accepts_shuffle_seed_and_debug_flags() {
    let cli = Cli::try_parse_from(["faber", "run", "--shuffle-seed", "0", "--debug", "x.fab"])
        .expect("parse run shuffle-seed and debug");
    let Some(crate::cli::Command::Run(args)) = cli.command else {
        panic!("expected run subcommand");
    };
    assert_eq!(args.shuffle_seed, Some(0));
    assert!(args.debug);
}

#[test]
fn test_accepts_only_in_flag() {
    let cli =
        Cli::try_parse_from(["faber", "test", "--only-in", "ci"]).expect("parse test --only-in");
    let Some(crate::cli::Command::Test(args)) = cli.command else {
        panic!("expected test subcommand");
    };
    assert_eq!(args.only_in.as_deref(), Some("ci"));
}

#[test]
fn cli_leaves_build_target_unset_when_omitted() {
    let build = Cli::try_parse_from(["faber", "build", "pkg"]).expect("parse build");
    let Some(crate::cli::Command::Build(args)) = build.command else {
        panic!("expected build subcommand");
    };
    assert_eq!(args.target, None);
    assert_eq!(args.out_dir, None);
    assert_eq!(args.input, "pkg");
}

#[test]
fn cli_parses_build_output_and_mode_flags() {
    let build = Cli::try_parse_from([
        "faber",
        "build",
        "--out-dir",
        "dist",
        "--package",
        "--release",
        "--format",
        "--linter",
        "pkg",
    ])
    .expect("parse build flags");
    let Some(crate::cli::Command::Build(args)) = build.command else {
        panic!("expected build subcommand");
    };
    assert_eq!(args.out_dir, Some(std::path::PathBuf::from("dist")));
    assert!(args.routing.package);
    assert!(args.release);
    assert!(args.format);
    assert!(args.linter);
    assert_eq!(args.input, "pkg");
}

#[test]
fn cli_rejects_retired_fmir_targets() {
    for command in ["check"] {
        for target in ["fmir", "fmir-text"] {
            let err = Cli::try_parse_from(["faber", command, "--target", target, "pkg"])
                .expect_err("retired target must be rejected");
            assert_eq!(err.kind(), clap::error::ErrorKind::InvalidValue);
        }
    }
    for target in ["fmir", "fmir-text"] {
        let cli = Cli::try_parse_from(["faber", "build", "--target", target, "pkg"])
            .expect("parse build target");
        let Some(crate::cli::Command::Build(args)) = cli.command else {
            panic!("expected build subcommand");
        };
        assert_eq!(args.target.as_deref(), Some(target));
        assert!(!crate::commands::emitter_plugin::is_builtin_target(target));
    }
    // `emit` accepts the raw spelling and dispatches it to the external emitter route, which
    // does not normalize a retired spelling to a builtin target.
    for target in ["fmir", "fmir-text"] {
        let cli = Cli::try_parse_from(["faber", "emit", "--target", target, "pkg"])
            .unwrap_or_else(|err| panic!("parse emit target {target}: {err}"));
        let Some(crate::cli::Command::Emit(args)) = cli.command else {
            panic!("expected emit subcommand for target {target}");
        };
        assert_eq!(args.target, target);
        assert!(
            !crate::commands::emitter_plugin::is_builtin_target(&args.target),
            "{target} must not normalize to a builtin target"
        );
    }
}

#[test]
fn cli_parses_complexity_budget_on_check() {
    let check = Cli::try_parse_from(["faber", "check", "--complexity-budget", "7", "main.fab"])
        .expect("parse check complexity budget");
    let Some(crate::cli::Command::Check(args)) = check.command else {
        panic!("expected check subcommand");
    };
    assert_eq!(args.complexity_budget, Some(7));
}

#[test]
fn cli_complexity_budget_absent_defaults_to_none_on_check() {
    let check = Cli::try_parse_from(["faber", "check", "main.fab"]).expect("parse check");
    let Some(crate::cli::Command::Check(args)) = check.command else {
        panic!("expected check subcommand");
    };
    assert_eq!(args.complexity_budget, None);
}

#[test]
fn cli_complexity_budget_accepts_zero_and_rejects_non_numeric() {
    let check_zero =
        Cli::try_parse_from(["faber", "check", "--complexity-budget", "0", "main.fab"])
            .expect("budget 0 disables W0046 and must parse");
    let Some(crate::cli::Command::Check(args)) = check_zero.command else {
        panic!("expected check subcommand");
    };
    assert_eq!(args.complexity_budget, Some(0));

    let kernel_zero = Cli::try_parse_from([
        "faber",
        "check",
        "--kernel-complexity-budget",
        "0",
        "main.fab",
    ])
    .expect("kernel budget 0 disables W0046 for kernels and must parse");
    let Some(crate::cli::Command::Check(args)) = kernel_zero.command else {
        panic!("expected check subcommand");
    };
    assert_eq!(args.kernel_complexity_budget, Some(0));

    let text = Cli::try_parse_from(["faber", "check", "--complexity-budget", "abc", "main.fab"]);
    assert!(
        text.is_err(),
        "non-numeric budget must fail clap u32 parsing"
    );
    let kernel_text = Cli::try_parse_from([
        "faber",
        "check",
        "--kernel-complexity-budget",
        "abc",
        "main.fab",
    ]);
    assert!(
        kernel_text.is_err(),
        "non-numeric kernel budget must fail clap u32 parsing"
    );
}

#[test]
fn cli_parses_locale_on_check() {
    let check = Cli::try_parse_from(["faber", "check", "--locale", "zh-Hans", "main.fab"])
        .expect("parse check reader locale");
    let Some(crate::cli::Command::Check(args)) = check.command else {
        panic!("expected check subcommand");
    };
    assert_eq!(args.source.locale.as_deref(), Some("zh-Hans"));
    assert_eq!(args.diagnostics.diagnostics_locale.as_deref(), None);
}

#[test]
fn cli_parses_diagnostics_locale_on_check() {
    let check = Cli::try_parse_from([
        "faber",
        "check",
        "--locale",
        "zh-Hans",
        "--diagnostics-locale",
        "th-TH",
        "main.fab",
    ])
    .expect("parse check diagnostic locale");
    let Some(crate::cli::Command::Check(args)) = check.command else {
        panic!("expected check subcommand");
    };
    assert_eq!(args.source.locale.as_deref(), Some("zh-Hans"));
    assert_eq!(
        args.diagnostics.diagnostics_locale.as_deref(),
        Some("th-TH")
    );
}

#[test]
fn cli_parses_diagnostics_locale_on_build_run_test_emit() {
    for (cmd, argv) in [
        (
            "build",
            vec!["faber", "build", "--diagnostics-locale", "en", "main.fab"],
        ),
        (
            "run",
            vec!["faber", "run", "--diagnostics-locale", "en", "main.fab"],
        ),
        (
            "test",
            vec!["faber", "test", "--diagnostics-locale", "en", "main.fab"],
        ),
        (
            "emit",
            vec![
                "faber",
                "emit",
                "--diagnostics-locale",
                "en",
                "-t",
                "rust",
                "main.fab",
            ],
        ),
    ] {
        let parsed = Cli::try_parse_from(argv).unwrap_or_else(|e| panic!("parse {cmd}: {e}"));
        match (cmd, parsed.command) {
            ("build", Some(crate::cli::Command::Build(args))) => {
                assert_eq!(args.diagnostics.diagnostics_locale.as_deref(), Some("en"));
            }
            ("run", Some(crate::cli::Command::Run(args))) => {
                assert_eq!(args.diagnostics.diagnostics_locale.as_deref(), Some("en"));
            }
            ("test", Some(crate::cli::Command::Test(args))) => {
                assert_eq!(args.diagnostics.diagnostics_locale.as_deref(), Some("en"));
            }
            ("emit", Some(crate::cli::Command::Emit(args))) => {
                assert_eq!(args.diagnostics.diagnostics_locale.as_deref(), Some("en"));
            }
            other => panic!("unexpected parse for {cmd}: {other:?}"),
        }
    }
}

#[test]
fn cli_parses_locale_on_emit() {
    let emit = Cli::try_parse_from([
        "faber", "emit", "--locale", "zh-Hans", "-t", "rust", "main.fab",
    ])
    .expect("parse emit reader locale");
    let Some(crate::cli::Command::Emit(args)) = emit.command else {
        panic!("expected emit subcommand");
    };
    assert_eq!(args.source.locale.as_deref(), Some("zh-Hans"));
}

#[test]
fn cli_parses_locale_on_build() {
    let build = Cli::try_parse_from(["faber", "build", "--locale", "zh-Hans", "main.fab"])
        .expect("parse build reader locale");
    let Some(crate::cli::Command::Build(args)) = build.command else {
        panic!("expected build subcommand");
    };
    assert_eq!(args.source.locale.as_deref(), Some("zh-Hans"));
}

#[test]
fn cli_parses_locale_on_run() {
    let run = Cli::try_parse_from(["faber", "run", "--locale", "zh-Hans", "main.fab"])
        .expect("parse run reader locale");
    let Some(crate::cli::Command::Run(args)) = run.command else {
        panic!("expected run subcommand");
    };
    assert_eq!(args.source.locale.as_deref(), Some("zh-Hans"));
}

#[test]
fn cli_parses_locale_on_test() {
    let test = Cli::try_parse_from(["faber", "test", "--locale", "zh-Hans", "main.fab"])
        .expect("parse test reader locale");
    let Some(crate::cli::Command::Test(args)) = test.command else {
        panic!("expected test subcommand");
    };
    assert_eq!(args.source.locale.as_deref(), Some("zh-Hans"));
}

#[test]
fn cli_parses_convert_target_locale() {
    let convert = Cli::try_parse_from(["faber", "convert", "--to", "zh-Hans", "main.fab"])
        .expect("parse convert target locale");
    let Some(crate::cli::Command::Convert(args)) = convert.command else {
        panic!("expected convert subcommand");
    };
    assert_eq!(args.to, "zh-Hans");
}

#[test]
fn cli_convert_parses_write_flag() {
    let convert = Cli::try_parse_from(["faber", "convert", "--to", "en", "--write", "main.fab"])
        .expect("parse convert --write");
    let Some(crate::cli::Command::Convert(args)) = convert.command else {
        panic!("expected convert subcommand");
    };
    assert!(args.write && !args.check && !args.stdout);
}

#[test]
fn convert_help_states_report_default_and_write_flag() {
    let mut command = Cli::command();
    let convert = command
        .find_subcommand_mut("convert")
        .expect("convert subcommand")
        .render_long_help()
        .to_string();
    let words = convert.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        words.contains("Does not write unless `--write` is given"),
        "{convert}"
    );
    assert!(
        words.contains("Write converted source back to the file (default is report-only)"),
        "{convert}"
    );
}

#[test]
fn locale_command_help_states_complete_unit_and_resolution_contract() {
    let mut command = Cli::command();
    let format = command
        .find_subcommand_mut("format")
        .expect("format subcommand")
        .render_long_help()
        .to_string();
    let format_words = format.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        format_words.contains("Format complete Faber source units"),
        "{format}"
    );
    assert!(
        format_words.contains("frontmatter, then the package manifest"),
        "{format}"
    );
    assert!(format_words.contains("complete function or"), "{format}");
    assert!(format_words.contains("`main` unit"), "{format}");

    let mut command = Cli::command();
    let convert = command
        .find_subcommand_mut("convert")
        .expect("convert subcommand")
        .render_long_help()
        .to_string();
    let convert_words = convert.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        convert_words.contains("Convert complete Faber source units"),
        "{convert}"
    );
    assert!(convert_words.contains("--from"), "{convert}");
    assert!(
        convert_words.contains("one command-wide target pack"),
        "{convert}"
    );
    assert!(
        convert_words.contains("preserving unrelated metadata"),
        "{convert}"
    );
    assert!(convert_words.contains("wrapper such as"), "{convert}");
    assert!(convert_words.contains("main {"), "{convert}");
}

#[test]
fn cli_parses_check_flags_and_multiple_inputs() {
    let check = Cli::try_parse_from([
        "faber",
        "check",
        "--no-diagnostics",
        "--permissive",
        "--package",
        "main.fab",
        "other.fab",
    ])
    .expect("parse check flags");
    let Some(crate::cli::Command::Check(args)) = check.command else {
        panic!("expected check subcommand");
    };
    assert!(args.diagnostics.no_diagnostics);
    assert!(args.permissive);
    assert!(args.routing.package);
    assert_eq!(args.input, vec!["main.fab", "other.fab"]);

    assert!(
        Cli::try_parse_from(["faber", "check", "--diagnostics"]).is_err(),
        "--diagnostics is removed rather than kept as an alias"
    );
}

#[test]
fn cli_build_rejects_extra_direct_inputs() {
    let error = Cli::try_parse_from(["faber", "build", "main.fab", "other.fab"])
        .expect_err("build extra direct inputs");
    let rendered = error.to_string();
    assert!(rendered.contains("unexpected argument 'other.fab'"));
    assert!(rendered.contains("Usage: faber build [OPTIONS] [PATH]"));
}

#[test]
fn cli_run_rejects_extra_direct_inputs_without_double_dash() {
    let error = Cli::try_parse_from(["faber", "run", "main.fab", "other.fab"])
        .expect_err("run extra direct inputs without --");
    let rendered = error.to_string();
    assert!(rendered.contains("unexpected argument 'other.fab'"));
    assert!(rendered.contains("Usage: faber run [OPTIONS] [PATH] [-- <ARGS>...]"));
}

#[test]
fn cli_rejects_conflicting_format_output_modes() {
    let error = Cli::try_parse_from(["faber", "format", "--check", "--stdout", "main.fab"])
        .expect_err("format output mode conflict");
    let rendered = error.to_string();
    assert!(rendered.contains("--check"));
    assert!(rendered.contains("--stdout"));
}

#[test]
fn cli_parses_format_write_flag() {
    let format = Cli::try_parse_from(["faber", "format", "--write", "main.fab"])
        .expect("parse format --write");
    let Some(crate::cli::Command::Format(args)) = format.command else {
        panic!("expected format subcommand");
    };
    assert!(args.write);
    assert!(!args.stdout);
    assert_eq!(args.paths, vec![std::path::PathBuf::from("main.fab")]);
}

#[test]
fn cli_rejects_format_write_with_stdout() {
    let error = Cli::try_parse_from(["faber", "format", "--write", "--stdout", "main.fab"])
        .expect_err("format --write conflicts with --stdout");
    let rendered = error.to_string();
    assert!(rendered.contains("--write"));
    assert!(rendered.contains("--stdout"));
}

#[test]
fn cli_format_default_mode_is_report_only() {
    let format = Cli::try_parse_from(["faber", "format", "main.fab"]).expect("parse format");
    let Some(crate::cli::Command::Format(args)) = format.command else {
        panic!("expected format subcommand");
    };
    assert!(!args.write);
    assert!(!args.check);
    assert!(!args.stdout);
}

#[test]
fn cli_parses_format_check_flag() {
    let format = Cli::try_parse_from(["faber", "format", "--check"]).expect("parse format --check");
    let Some(crate::cli::Command::Format(args)) = format.command else {
        panic!("expected format subcommand");
    };
    assert!(args.check);
    assert!(!args.write);
}

#[test]
fn cli_rejects_format_write_with_check() {
    let error = Cli::try_parse_from(["faber", "format", "--write", "--check", "main.fab"])
        .expect_err("format --write conflicts with --check");
    let rendered = error.to_string();
    assert!(rendered.contains("--write"));
    assert!(rendered.contains("--check"));
}

#[test]
fn cli_path_defaults_to_current_directory() {
    let check = Cli::try_parse_from(["faber", "check"]).expect("parse bare check");
    let Some(crate::cli::Command::Check(check_args)) = check.command else {
        panic!("expected check subcommand");
    };
    assert_eq!(check_args.input, vec!["."]);

    let build = Cli::try_parse_from(["faber", "build"]).expect("parse bare build");
    let Some(crate::cli::Command::Build(build_args)) = build.command else {
        panic!("expected build subcommand");
    };
    assert_eq!(build_args.input, ".");

    let doc = Cli::try_parse_from(["faber", "doc"]).expect("parse bare doc");
    let Some(crate::cli::Command::Doc(doc_args)) = doc.command else {
        panic!("expected doc subcommand");
    };
    assert_eq!(doc_args.input, std::path::PathBuf::from("."));

    let cost = Cli::try_parse_from(["faber", "cost"]).expect("parse bare cost");
    let Some(crate::cli::Command::Cost(cost_args)) = cost.command else {
        panic!("expected cost subcommand");
    };
    assert_eq!(cost_args.input, vec!["."]);

    let verify =
        Cli::try_parse_from(["faber", "library", "verify"]).expect("parse bare library verify");
    let Some(crate::cli::Command::Library(crate::cli::LibraryArgs {
        command: crate::cli::LibraryCommand::Verify(verify_args),
    })) = verify.command
    else {
        panic!("expected library verify subcommand");
    };
    assert_eq!(verify_args.input, std::path::PathBuf::from("."));

    let mut root = Cli::command();
    for name in [
        "build", "check", "doc", "cost", "emit", "run", "test", "init",
    ] {
        let help = root
            .find_subcommand_mut(name)
            .unwrap_or_else(|| panic!("{name} subcommand"))
            .render_help()
            .to_string();
        assert!(
            help.contains("PATH"),
            "{name} help must use PATH placeholder:\n{help}"
        );
    }
}

#[test]
fn cli_doc_help_documents_norma_module_inputs() {
    let mut root = Cli::command();
    let help = root
        .find_subcommand_mut("doc")
        .expect("doc subcommand")
        .render_help()
        .to_string();
    assert!(
        help.contains("norma:<module>"),
        "doc help must document Norma module inputs:\n{help}"
    );
}

#[test]
fn cli_explicit_stdin_and_mixed_input_validation() {
    // Emit and source-reading debug phases require explicit input (never silently block on stdin).
    assert!(Cli::try_parse_from(["faber", "emit"]).is_err());
    for phase in ["lex", "parse", "hir", "mir", "cli-ir"] {
        assert!(
            Cli::try_parse_from(["faber", "debug", phase]).is_err(),
            "debug {phase} without input must fail"
        );
        Cli::try_parse_from(["faber", "debug", phase, "-"])
            .unwrap_or_else(|err| panic!("debug {phase} - must parse: {err}"));
    }
    // `debug hir --load <file>` stays valid without a source path, while non-HIR phases reject `--load`.
    for non_hir in ["lex", "parse", "mir", "cli-ir"] {
        assert!(
            Cli::try_parse_from(["faber", "debug", non_hir, "--load", "unit.fab"]).is_err(),
            "debug {non_hir} must reject --load"
        );
    }
    let hir_load = Cli::try_parse_from(["faber", "debug", "hir", "--load", "unit.fab"])
        .expect("debug hir --load must parse without source path");
    let Some(crate::cli::Command::Debug(crate::cli::DebugArgs {
        command: crate::cli::DebugCommand::Hir(hir_args),
    })) = hir_load.command
    else {
        panic!("expected debug hir subcommand");
    };
    assert_eq!(hir_args.load, Some(std::path::PathBuf::from("unit.fab")));
    assert!(hir_args.input.is_empty());

    // Retired `--stdin` flag is rejected on format and convert.
    assert!(Cli::try_parse_from(["faber", "format", "--stdin"]).is_err());
    assert!(Cli::try_parse_from(["faber", "convert", "--to", "la", "--stdin"]).is_err());

    // Explicit `-` parses on format, convert, check, and emit.
    let fmt_dash = Cli::try_parse_from(["faber", "format", "-"]).expect("parse format -");
    let Some(crate::cli::Command::Format(fmt_args)) = fmt_dash.command else {
        panic!("expected format subcommand");
    };
    assert_eq!(fmt_args.paths, vec![std::path::PathBuf::from("-")]);

    // Helper rejects mixed `-` + path in both orders for source commands.
    assert!(
        crate::commands::validate_source_inputs(&["-".into(), "a.fab".into()], "check").is_err()
    );
    assert!(
        crate::commands::validate_source_inputs(&["a.fab".into(), "-".into()], "check").is_err()
    );
    assert!(crate::commands::validate_source_inputs(&["-".into()], "check").is_ok());

    // Helper resolves sole `-` for format/convert and rejects mixed paths or mode flags.
    let (paths, is_stdin) =
        crate::commands::resolve_rewrite_stdin(vec!["-".into()], false, false, false, "format")
            .expect("sole - resolves to stdin");
    assert!(paths.is_empty() && is_stdin);
    assert!(
        crate::commands::resolve_rewrite_stdin(
            vec!["-".into(), "a.fab".into()],
            false,
            false,
            false,
            "format"
        )
        .is_err()
    );
    assert!(
        crate::commands::resolve_rewrite_stdin(
            vec!["a.fab".into(), "-".into()],
            false,
            false,
            false,
            "format"
        )
        .is_err()
    );
    for (check, stdout, write) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        assert!(
            crate::commands::resolve_rewrite_stdin(
                vec!["-".into()],
                check,
                stdout,
                write,
                "format"
            )
            .is_err()
        );
    }
}

#[test]
fn format_help_states_report_default_and_write_flag() {
    let mut command = Cli::command();
    let format = command
        .find_subcommand_mut("format")
        .expect("format subcommand")
        .render_long_help()
        .to_string();
    let words = format.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        words.contains("Does not write unless `--write` is given"),
        "{format}"
    );
    assert!(
        words.contains("Write formatted source back to the file (default is report-only)"),
        "{format}"
    );
}

#[test]
fn cli_parses_diagnostics_locale_on_explain() {
    let explain = Cli::try_parse_from([
        "faber",
        "explain",
        "--diagnostics-locale",
        "zh-Hans",
        "SEM010.initializer_annotation_mismatch",
    ])
    .expect("parse explain diagnostic locale");
    let Some(crate::cli::Command::Explain(args)) = explain.command else {
        panic!("expected explain subcommand");
    };
    assert_eq!(args.diagnostics_locale.as_deref(), Some("zh-Hans"));
    assert_eq!(
        args.term_query().as_deref(),
        Some("SEM010.initializer_annotation_mismatch")
    );
}

#[test]
fn cli_parses_explain_multi_word_term() {
    let explain = Cli::try_parse_from(["faber", "explain", "main", "args"])
        .expect("parse multi-word explain term");
    let Some(crate::cli::Command::Explain(args)) = explain.command else {
        panic!("expected explain subcommand");
    };
    assert_eq!(args.term_query().as_deref(), Some("main args"));
}

#[test]
fn cli_parses_explain_json_term() {
    let json =
        Cli::try_parse_from(["faber", "explain", "--json", "nihil"]).expect("parse explain json");
    let Some(crate::cli::Command::Explain(json_args)) = json.command else {
        panic!("expected explain subcommand");
    };
    assert!(json_args.json);
    assert_eq!(json_args.term_query().as_deref(), Some("nihil"));
}

#[test]
fn cli_parses_explain_search() {
    let search = Cli::try_parse_from(["faber", "explain", "--search", "host"])
        .expect("parse explain search");
    let Some(crate::cli::Command::Explain(search_args)) = search.command else {
        panic!("expected explain subcommand");
    };
    assert_eq!(search_args.search.as_deref(), Some("host"));
    assert!(search_args.term_query().is_none());
}

#[test]
fn cli_parses_explain_list() {
    let list = Cli::try_parse_from(["faber", "explain", "--list"]).expect("parse explain list");
    let Some(crate::cli::Command::Explain(list_args)) = list.command else {
        panic!("expected explain subcommand");
    };
    assert!(list_args.list);
    assert!(list_args.term_query().is_none());
}

#[test]
fn cli_parses_explain_list_json() {
    let list = Cli::try_parse_from(["faber", "explain", "--list", "--json"])
        .expect("parse explain list json");
    let Some(crate::cli::Command::Explain(list_args)) = list.command else {
        panic!("expected explain subcommand");
    };
    assert!(list_args.list);
    assert!(list_args.json);
}

#[test]
fn cli_rejects_explain_json_without_term_or_list() {
    assert!(Cli::try_parse_from(["faber", "explain", "--json"]).is_err());
    assert!(Cli::try_parse_from(["faber", "explain", "--json", "--search", "host"]).is_err());
}

#[test]
fn cli_parses_explain_category() {
    let category = Cli::try_parse_from(["faber", "explain", "--category", "diagnostics"])
        .expect("parse explain category");
    let Some(crate::cli::Command::Explain(category_args)) = category.command else {
        panic!("expected explain subcommand");
    };
    assert_eq!(category_args.category.as_deref(), Some("diagnostics"));
    assert!(category_args.term_query().is_none());
}

#[test]
fn cli_rejects_explain_list_and_term() {
    let mixed = Cli::try_parse_from(["faber", "explain", "--list", "nihil"])
        .expect_err("list and term should conflict");
    let mixed_rendered = mixed.to_string();
    assert!(mixed_rendered.contains("--list"));
}

#[test]
fn cli_rejects_explain_search_and_json() {
    let search_json = Cli::try_parse_from(["faber", "explain", "--search", "host", "--json"])
        .expect_err("search and json should conflict");
    let search_json_rendered = search_json.to_string();
    assert!(search_json_rendered.contains("--search"));
    assert!(search_json_rendered.contains("--json"));
}

#[test]
fn cli_rejects_explain_search_and_category() {
    let search_category = Cli::try_parse_from([
        "faber",
        "explain",
        "--search",
        "host",
        "--category",
        "diagnostics",
    ])
    .expect_err("search and category should conflict");
    let search_category_rendered = search_category.to_string();
    assert!(search_category_rendered.contains("--search"));
    assert!(search_category_rendered.contains("--category"));
}

#[test]
fn cli_rejects_explain_list_and_diagnostics_locale() {
    let list_locale =
        Cli::try_parse_from(["faber", "explain", "--list", "--diagnostics-locale", "la"])
            .expect_err("list and diagnostic locale should conflict");
    let list_locale_rendered = list_locale.to_string();
    assert!(list_locale_rendered.contains("--list"));
    assert!(list_locale_rendered.contains("--diagnostics-locale"));
}

#[test]
fn cli_rejects_explain_search_and_diagnostics_locale() {
    let search_locale = Cli::try_parse_from([
        "faber",
        "explain",
        "--search",
        "host",
        "--diagnostics-locale",
        "la",
    ])
    .expect_err("search and diagnostic locale should conflict");
    let search_locale_rendered = search_locale.to_string();
    assert!(search_locale_rendered.contains("--search"));
    assert!(search_locale_rendered.contains("--diagnostics-locale"));
}

#[test]
fn cli_parses_explain_codes_with_json_and_diagnostics_locale() {
    let codes = Cli::try_parse_from([
        "faber",
        "explain",
        "--codes",
        "--json",
        "--diagnostics-locale",
        "la",
    ])
    .expect("parse explain codes with json and diagnostics locale");
    let Some(crate::cli::Command::Explain(args)) = codes.command else {
        panic!("expected explain subcommand");
    };
    assert!(args.codes);
    assert!(args.json);
    assert_eq!(args.diagnostics_locale.as_deref(), Some("la"));
    assert!(args.term_query().is_none());

    let conflict = Cli::try_parse_from(["faber", "explain", "--codes", "E0001"])
        .expect_err("codes and term should conflict");
    assert!(conflict.to_string().contains("--codes"));
}

#[test]
fn cli_rejects_explain_category_and_diagnostics_locale() {
    let category_locale = Cli::try_parse_from([
        "faber",
        "explain",
        "--category",
        "diagnostics",
        "--diagnostics-locale",
        "la",
    ])
    .expect_err("category and diagnostic locale should conflict");
    let category_locale_rendered = category_locale.to_string();
    assert!(category_locale_rendered.contains("--category"));
    assert!(category_locale_rendered.contains("--diagnostics-locale"));
}

#[test]
fn cli_rejects_explain_json_without_term() {
    let error =
        Cli::try_parse_from(["faber", "explain", "--json"]).expect_err("json requires a term");
    let rendered = error.to_string();
    assert!(rendered.contains("--json"));
    // Usage is now `<TERM|--list>`; `<TERM` is the stable prefix.
    assert!(rendered.contains("<TERM") || rendered.contains("<term"));
}

#[test]
fn cli_rejects_explain_diagnostics_locale_without_term() {
    let error = Cli::try_parse_from(["faber", "explain", "--diagnostics-locale", "la"])
        .expect_err("diagnostic locale requires a term");
    let rendered = error.to_string();
    assert!(rendered.contains("required arguments were not provided"));
    assert!(rendered.contains("<TERM") || rendered.contains("<term"));
}

#[test]
fn cli_parses_explain_diagnostics_locale_with_term() {
    let cli = Cli::try_parse_from([
        "faber",
        "explain",
        "--diagnostics-locale",
        "th-TH",
        "SEM010",
    ])
    .expect("parse explain diagnostic locale");
    let Some(crate::cli::Command::Explain(args)) = cli.command else {
        panic!("expected explain subcommand");
    };
    assert_eq!(args.diagnostics_locale.as_deref(), Some("th-TH"));
    assert_eq!(args.term_query().as_deref(), Some("SEM010"));
}

#[test]
fn cli_parses_library_verify_subcommand() {
    let cli = Cli::try_parse_from(["faber", "library", "verify", "--target", "rust", "sqlite"])
        .expect("parse library verify");
    let Some(crate::cli::Command::Library(crate::cli::LibraryArgs {
        command: crate::cli::LibraryCommand::Verify(args),
    })) = cli.command
    else {
        panic!("expected library verify subcommand");
    };
    assert_eq!(args.target, "rust");
    assert_eq!(args.input, std::path::PathBuf::from("sqlite"));
}

#[test]
fn cli_init_defaults_to_current_directory() {
    let cli = Cli::try_parse_from(["faber", "init"]).expect("parse init");
    let Some(crate::cli::Command::Init(args)) = cli.command else {
        panic!("expected init subcommand");
    };
    assert_eq!(args.path, std::path::PathBuf::from("."));
}

#[test]
fn init_scaffold_is_en_surface_so_fresh_package_checks() {
    // Regression (2026-08-15): the scaffold used latin keywords while
    // untagged sources parse on the en surface, so `faber init` produced a
    // package that failed its own `faber check`.
    // Regression (W0064): the scaffold used the deprecated `print` statement,
    // so a fresh package warned on every check; it prints through `faber:console`.
    let dir = std::env::temp_dir().join(format!(
        "faber-init-test-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("create temp root");
    let project = dir.join("demo");
    crate::commands::init::scaffold(&project, "demo").expect("scaffold");
    let entry = std::fs::read_to_string(project.join("src/main.fab")).expect("read scaffold");
    assert!(
        entry.starts_with("import from \"faber:console\"")
            && entry.contains("console.print(\"Hello, world!\")"),
        "scaffold must be en surface and use faber:console, got: {entry}"
    );
    assert!(
        !entry.contains("print \""),
        "scaffold must not use the deprecated print statement (W0064), got: {entry}"
    );
    #[cfg(feature = "mir-clif")]
    {
        faber_cli::library::configure_embedded_library_home_if_unset();
        let result = faber_cli::package::compile_clif_package_input(&project);
        assert!(
            result.output.is_some(),
            "fresh package must compile for a native build: {:?}",
            result.diagnostics
        );
        assert!(
            result.diagnostics.is_empty(),
            "fresh package must compile without diagnostics: {:?}",
            result.diagnostics
        );
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cli_test_defaults_to_current_directory() {
    let test = Cli::try_parse_from(["faber", "test"]).expect("parse test defaults");
    let Some(crate::cli::Command::Test(test_args)) = test.command else {
        panic!("expected test subcommand");
    };
    assert_eq!(test_args.path, std::path::PathBuf::from("."));
    assert!(test_args.filter.is_none());
    assert!(!test_args.exact);
    assert!(!test_args.nocapture);
    assert!(!test_args.json);
    assert!(!test_args.include_ignored);
}

#[test]
fn cli_library_verify_defaults_to_current_dir_and_rust_target() {
    let cli =
        Cli::try_parse_from(["faber", "library", "verify"]).expect("parse library verify defaults");
    let Some(crate::cli::Command::Library(crate::cli::LibraryArgs {
        command: crate::cli::LibraryCommand::Verify(args),
    })) = cli.command
    else {
        panic!("expected library verify subcommand");
    };
    assert_eq!(args.target, "rust");
    assert_eq!(args.input, std::path::PathBuf::from("."));

    let explicit = Cli::try_parse_from(["faber", "library", "verify", "sqlite"])
        .expect("parse library verify explicit path");
    let Some(crate::cli::Command::Library(crate::cli::LibraryArgs {
        command: crate::cli::LibraryCommand::Verify(args),
    })) = explicit.command
    else {
        panic!("expected library verify subcommand");
    };
    assert_eq!(args.target, "rust");
    assert_eq!(args.input, std::path::PathBuf::from("sqlite"));
}

#[test]
fn verify_library_long_help_states_faber_toml_requirement() {
    let mut command = Cli::command();
    let library = command
        .find_subcommand_mut("library")
        .expect("library subcommand");
    let verify_library = library
        .find_subcommand_mut("verify")
        .expect("library verify subcommand");
    let help = verify_library.render_long_help().to_string();

    assert!(
        help.contains("Requires a faber.toml manifest at the library root"),
        "library verify --help must state the faber.toml requirement:\n{help}"
    );
}

#[test]
fn verify_library_missing_manifest_names_sought_faber_toml_path() {
    let dir = std::env::temp_dir().join(format!(
        "faber-verify-library-missing-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).expect("create manifest-less dir");
    let sought = dir.join("faber.toml");
    let diagnostics = faber_cli::package::verify_library_bindings(&dir, "rust")
        .expect_err("manifest-less dir must fail at faber.toml");
    std::fs::remove_dir_all(&dir).ok();

    let names_sought = diagnostics.iter().any(|diagnostic| {
        diagnostic.file == sought.display().to_string()
            || diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "path" && arg.value == sought.display().to_string())
    });
    assert!(
        names_sought,
        "verify-library on a manifest-less dir must name the sought faber.toml path: {diagnostics:?}"
    );
}

#[test]
fn cli_standardized_options_accept_unified_spellings_and_reject_retired_flags() {
    // `-t` short flag on `corpus` and `library verify`.
    let corpus = Cli::try_parse_from(["faber", "corpus", "corpus/reference", "-t", "clif-jit"])
        .expect("parse corpus -t");
    let Some(crate::cli::Command::Corpus(corpus_args)) = corpus.command else {
        panic!("expected corpus subcommand");
    };
    assert_eq!(corpus_args.run_args().target, "clif-jit");

    let verify = Cli::try_parse_from(["faber", "library", "verify", "-t", "wgsl-text"])
        .expect("parse library verify -t");
    let Some(crate::cli::Command::Library(crate::cli::LibraryArgs {
        command: crate::cli::LibraryCommand::Verify(verify_args),
    })) = verify.command
    else {
        panic!("expected library verify subcommand");
    };
    assert_eq!(verify_args.target, "wgsl-text");

    // Retired `test` flags: `--format`, `--test-threads`, `--ignored`.
    assert!(Cli::try_parse_from(["faber", "test", "pkg", "--format", "json"]).is_err());
    assert!(Cli::try_parse_from(["faber", "test", "pkg", "--test-threads", "4"]).is_err());
    assert!(Cli::try_parse_from(["faber", "test", "pkg", "--ignored"]).is_err());

    // `--include-ignored` and `--json` remain supported.
    let test = Cli::try_parse_from(["faber", "test", "pkg", "--json", "--include-ignored"])
        .expect("parse test --json --include-ignored");
    let Some(crate::cli::Command::Test(test_args)) = test.command else {
        panic!("expected test subcommand");
    };
    assert!(test_args.json);
    assert!(test_args.include_ignored);
}

#[test]
fn cli_parses_host_manifest_json_subcommand() {
    let cli =
        Cli::try_parse_from(["faber", "host", "manifest", "--json"]).expect("parse host manifest");
    let Some(crate::cli::Command::Host(args)) = cli.command else {
        panic!("expected host subcommand");
    };
    assert!(matches!(
        args.command,
        crate::commands::host::HostCommand::Manifest(crate::commands::host::ManifestArgs {
            json: true
        })
    ));
}

#[test]
fn cli_parses_emit_reflection_flag() {
    let cli = Cli::try_parse_from([
        "faber",
        "emit",
        "--reflection",
        "-t",
        "wgsl-text",
        "main.fab",
    ])
    .expect("parse emit");
    let Some(crate::cli::Command::Emit(args)) = cli.command else {
        panic!("expected emit subcommand");
    };
    assert!(args.reflection);
    assert_eq!(args.target, "wgsl-text");
}

#[test]
fn cli_rejects_unknown_subcommand() {
    let err = Cli::try_parse_from(["faber", "unknown-command"])
        .expect_err("unknown subcommand must be rejected");
    assert!(matches!(
        err.kind(),
        clap::error::ErrorKind::InvalidSubcommand | clap::error::ErrorKind::UnknownArgument
    ));
}

#[test]
fn cli_build_defaults_to_current_directory() {
    let cli = Cli::try_parse_from(["faber", "build"]).expect("build defaults to current dir");
    let Some(crate::cli::Command::Build(args)) = cli.command else {
        panic!("expected build subcommand");
    };
    assert_eq!(args.input, ".");
}

#[test]
fn cli_defaults_emit_target_to_rust() {
    let cli =
        Cli::try_parse_from(["faber", "emit", "main.fab"]).expect("parse emit default target");
    let Some(crate::cli::Command::Emit(args)) = cli.command else {
        panic!("expected emit subcommand");
    };
    assert_eq!(args.target, "rust");
}

#[test]
fn cli_parses_doctor_subcommand() {
    let cli = Cli::try_parse_from(["faber", "doctor"]).expect("parse doctor");
    assert!(matches!(cli.command, Some(crate::cli::Command::Doctor(_))));
}

#[test]
fn check_accepts_library_home_flag() {
    let cli = Cli::try_parse_from(["faber", "check", "--library-home", "/x", "main.fab"])
        .expect("parse check --library-home");
    let Some(crate::cli::Command::Check(args)) = cli.command else {
        panic!("expected check subcommand");
    };
    assert_eq!(
        args.library.library_home.as_deref(),
        Some(std::path::Path::new("/x"))
    );
    let (flag, probe) = crate::cli::Command::Check(args).library_home_inputs();
    assert_eq!(flag.as_deref(), Some(std::path::Path::new("/x")));
    assert_eq!(probe.as_deref(), Some(std::path::Path::new("main.fab")));
}

#[test]
fn format_accepts_library_home_flag() {
    let cli = Cli::try_parse_from(["faber", "format", "--library-home", "/x", "src/main.fab"])
        .expect("parse format --library-home");
    let Some(crate::cli::Command::Format(args)) = cli.command else {
        panic!("expected format subcommand");
    };
    assert_eq!(
        args.library.library_home.as_deref(),
        Some(std::path::Path::new("/x"))
    );
    let (flag, probe) = crate::cli::Command::Format(args).library_home_inputs();
    assert_eq!(flag.as_deref(), Some(std::path::Path::new("/x")));
    assert_eq!(probe.as_deref(), Some(std::path::Path::new("src/main.fab")));
}

#[test]
fn cli_parses_library_check_subcommand() {
    let cli = Cli::try_parse_from([
        "faber",
        "library",
        "check",
        "norma",
        "--library-home",
        "/tmp/libs",
    ])
    .expect("parse library check");
    let command = cli.command.expect("library subcommand");
    assert_eq!(
        command.library_home_inputs(),
        (Some(std::path::PathBuf::from("/tmp/libs")), None)
    );
    let crate::cli::Command::Library(crate::cli::LibraryArgs {
        command: crate::cli::LibraryCommand::Check(args),
    }) = command
    else {
        panic!("expected library check subcommand");
    };
    assert_eq!(args.name, "norma");
}

#[test]
fn emit_installs_the_embedded_library_fallback_for_every_target() {
    // The single-file emit lanes (go, ts, python, c, clif) resolve
    // imports through the standalone module resolver; on a released or
    // relocated binary that resolver has no in-tree `native/norma/` to fall back to, so
    // dispatch must install the embedded Norma home for Emit exactly as it
    // already does for Format. A missing gate refused `norma:*` single-file
    // emits with PKG001 `unknown_library_module` while the package-routed
    // targets (rust, fmir, …) and `faber check` passed.
    for target in ["go", "ts", "python", "c", "clif"] {
        let cli = Cli::try_parse_from(["faber", "emit", "--target", target, "main.fab"])
            .unwrap_or_else(|err| panic!("parse emit --target {target}: {err}"));
        let command = cli.command.expect("emit subcommand");
        assert!(
            command.installs_embedded_library_fallback(),
            "emit --target {target} must install the embedded library fallback"
        );
    }
    let cli = Cli::try_parse_from(["faber", "emit", "main.fab"]).expect("parse emit default");
    assert!(
        cli.command
            .expect("emit subcommand")
            .installs_embedded_library_fallback()
    );
    let cli = Cli::try_parse_from(["faber", "format"]).expect("parse format");
    assert!(
        cli.command
            .expect("format subcommand")
            .installs_embedded_library_fallback()
    );
}

#[test]
fn test_and_verify_install_the_embedded_library_fallback() {
    // The single-file `test` lane lowers the input through the
    // standalone module resolver; on a released or relocated binary with no
    // in-tree `native/norma/` they refused `norma:*` imports with PKG001
    // `unknown_library_module` while `run`, `check`, `doc` and `cost` passed.
    // Dispatch must install the embedded Norma home for them exactly as it
    // already does for Emit and Format.
    for argv in [vec!["faber", "test", "main.fab"]] {
        let cli = Cli::try_parse_from(argv.clone()).unwrap_or_else(|err| {
            panic!("parse {}: {err}", argv.join(" "));
        });
        let command = cli.command.expect("subcommand");
        assert!(
            command.installs_embedded_library_fallback(),
            "{command:?} must install the embedded library fallback"
        );
    }
}

#[test]
fn build_installs_the_embedded_library_fallback_on_its_single_file_lanes() {
    // `faber build` routes a lone `.fab` file through the package loader for
    // the package targets but through the standalone single-file path for
    // `go`, `ts`, `python` and `c` (package/cmd.rs
    // `use_package_compiler`); those lanes refuse `norma:*` imports with
    // PKG001 `unknown_library_module` on a released or relocated binary
    // unless dispatch installs the embedded home. A manifest-named target
    // routes the same way as an explicit `--target`.
    for target in ["go", "ts", "python", "c"] {
        let cli = Cli::try_parse_from(["faber", "build", "--target", target, "main.fab"])
            .unwrap_or_else(|err| panic!("parse build --target {target}: {err}"));
        let command = cli.command.expect("build subcommand");
        assert!(
            command.installs_embedded_library_fallback(),
            "build --target {target} on a lone file must install the embedded library fallback"
        );
    }

    let manifest_dir = tempfile::tempdir().expect("temp");
    std::fs::create_dir_all(manifest_dir.path().join("src")).expect("package src");
    std::fs::write(
        manifest_dir.path().join("faber.toml"),
        "[package]\nname = \"lane\"\n\n[build]\ntarget = \"go\"\n",
    )
    .expect("manifest");
    let entry = manifest_dir.path().join("src/main.fab");
    std::fs::write(&entry, "main {\n}\n").expect("entry");
    let cli = Cli::try_parse_from(["faber", "build", entry.to_str().expect("utf-8 path")])
        .expect("parse build with manifest target");
    assert!(
        cli.command
            .expect("build subcommand")
            .installs_embedded_library_fallback(),
        "a manifest naming a single-file-lane target routes the same as --target"
    );
}

#[test]
fn build_package_lanes_do_not_install_the_embedded_library_fallback() {
    // Package-routed builds resolve imports through the package loader,
    // which falls back to the embedded home itself; pre-installing it as the
    // configured setting would only materialize the embedded runtime for a
    // lane that does not need it.
    for argv in [
        vec!["faber", "build", "--target", "rust", "main.fab"],
        vec!["faber", "build", "--package", "--target", "go", "main.fab"],
    ] {
        let cli = Cli::try_parse_from(argv.clone())
            .unwrap_or_else(|err| panic!("parse {}: {err}", argv.join(" ")));
        let command = cli.command.expect("build subcommand");
        assert!(
            !command.installs_embedded_library_fallback(),
            "{command:?} is package-routed and must not install the fallback"
        );
    }

    let package_dir = tempfile::tempdir().expect("temp");
    std::fs::create_dir_all(package_dir.path().join("src")).expect("package src");
    std::fs::write(package_dir.path().join("src/main.fab"), "main {\n}\n").expect("entry");
    let dir_arg = package_dir.path().to_str().expect("utf-8 path");
    let cli = Cli::try_parse_from(["faber", "build", dir_arg]).expect("parse build <dir>");
    assert!(
        !cli.command
            .expect("build subcommand")
            .installs_embedded_library_fallback(),
        "a directory input is package-routed"
    );
}

#[test]
fn check_air_installs_the_embedded_library_fallback() {
    // `faber check --air` keeps a plain file in the single-file pipeline
    // (the advisory AIR report is single-file only); that lane resolves
    // imports through the standalone module resolver and needs the embedded
    // home on a released binary. Plain `check` routes `.fab` inputs through
    // the package loader and needs no pre-installed home.
    let cli =
        Cli::try_parse_from(["faber", "check", "--air", "main.fab"]).expect("parse check --air");
    assert!(
        cli.command
            .expect("check subcommand")
            .installs_embedded_library_fallback(),
        "check --air stays on the single-file pipeline"
    );
    let cli = Cli::try_parse_from(["faber", "check", "main.fab"]).expect("parse check");
    assert!(
        !cli.command
            .expect("check subcommand")
            .installs_embedded_library_fallback(),
        "plain check routes a .fab input through the package loader"
    );
}

#[test]
fn convert_installs_embedded_library_fallback_and_probes_input() {
    let cli = Cli::try_parse_from(["faber", "convert", "--to", "la", "src/main.fab"])
        .expect("parse convert with input");
    let command = cli.command.expect("convert subcommand");
    let (flag, probe) = command.library_home_inputs();
    assert_eq!(flag, None, "convert has no explicit library-home flag");
    assert_eq!(
        probe.as_deref(),
        Some(std::path::Path::new("src/main.fab")),
        "convert must probe its input for the manifest library home"
    );
    assert!(
        command.installs_embedded_library_fallback(),
        "convert must install the embedded library fallback"
    );

    let cli =
        Cli::try_parse_from(["faber", "convert", "--to", "la", "-"]).expect("parse convert stdin");
    assert!(
        cli.command
            .expect("convert stdin subcommand")
            .installs_embedded_library_fallback(),
        "stdin conversion also resolves Norma imports"
    );
}

#[test]
fn corpus_installs_embedded_library_fallback_and_probes_input() {
    let cli = Cli::try_parse_from(["faber", "corpus", "corpus/reference", "--target", "c"])
        .expect("parse corpus");
    let command = cli.command.expect("corpus subcommand");
    let (flag, probe) = command.library_home_inputs();
    assert_eq!(flag, None, "corpus has no explicit library-home flag");
    assert_eq!(
        probe.as_deref(),
        Some(std::path::Path::new("corpus/reference")),
        "corpus must probe its suite input for the manifest library home"
    );
    assert!(
        command.installs_embedded_library_fallback(),
        "corpus must install the embedded library fallback for in-process targets"
    );
}

#[test]
fn provenance_reporting_commands_never_install_the_embedded_fallback() {
    // `doctor` and `check-library` report the resolved library home's
    // provenance themselves; a pre-installed home would misreport the
    // embedded home as configured.
    for argv in [
        vec!["faber", "doctor"],
        vec!["faber", "library", "check", "norma"],
    ] {
        let cli = Cli::try_parse_from(argv).expect("parse provenance command");
        let command = cli.command.expect("subcommand");
        assert!(
            !command.installs_embedded_library_fallback(),
            "{command:?} must not pre-install the embedded home"
        );
    }
}

#[test]
fn check_long_help_discloses_library_resolution() {
    let mut command = Cli::command();
    let check = command
        .find_subcommand_mut("check")
        .expect("check subcommand");
    let help = check.render_long_help().to_string();

    assert!(
        help.contains("--library-home"),
        "check --help must name --library-home:\n{help}"
    );
    assert!(
        help.contains("the embedded Norma is used"),
        "check --help must name the embedded library home:\n{help}"
    );
    assert!(
        help.contains("faber.toml"),
        "check --help must name the manifest requirement:\n{help}"
    );
    assert!(
        help.contains("locale = \"la\""),
        "check --help must document the locale = \"la\" pin trap:\n{help}"
    );
    assert!(
        help.contains("builtin"),
        "check --help must name the builtin-vs-package taxonomy:\n{help}"
    );
}

#[test]
fn check_long_help_states_check_ownership_split() {
    let mut command = Cli::command();
    let check = command
        .find_subcommand_mut("check")
        .expect("check subcommand");
    let help = check.render_long_help().to_string();
    let help_line = help
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();

    assert!(
        help_line.contains("single-file compiler-dev checks"),
        "faber check --help must state radix owns single-file compiler-dev checks:\n{help}"
    );
    assert!(
        help_line.contains("package checking, including auto-detected packages"),
        "faber check --help must state faber owns package checking, including auto-detected packages:\n{help}"
    );
}

#[test]
fn check_file_package_refusal_matches_radix_rerun_instruction() {
    assert_eq!(
        crate::commands::PACKAGE_CHECK_MESSAGE,
        "error: package checking is owned by the `faber` tool; rerun with `faber check --package`"
    );
}

#[test]
fn check_library_long_help_states_v1_library_home_rule() {
    let mut command = Cli::command();
    let library = command
        .find_subcommand_mut("library")
        .expect("library subcommand");
    let check_library = library
        .find_subcommand_mut("check")
        .expect("library check subcommand");
    let help = check_library.render_long_help().to_string();

    assert!(help.contains("library home"));
    assert!(help.contains("does not parse"));
    assert!(help.contains("cista.toml"));
    assert!(help.contains("scripta/check-source"));
}

/// ALA-3 fixture: every verdict kind — annotated ADMISSIBLE (kernel entry),
/// unannotated ADMISSIBLE (unroll note), WOULD-REJECT own-body, WOULD-REJECT
/// via callee closure, NOT-A-TARGET. Latin surface: file mode uses the
/// canonical Latin reader. The kernel entry takes a `numerus<i32>` operand so
/// its `+ 1` store is proven to fit (ruling 25, air1).
const ALL_FOUR_VERDICTS: &str = r#"+++
locale = "la"
+++
@ radix lane "air"
functio computus_purus(i32 x) → signatus {
    redde x + 1
}

functio computus_gyrum() → fractus {
    sit fractus total ← 0.0
    itera ab 0‥10 per 2 sit i {
        total ← total + 1.0
    }
    redde total
}

functio impura(signatus x) → signatus {
    varia signatus total ← x
    total ← total + 1
    redde total
}

functio caller(signatus x) → signatus {
    redde impura(x)
}

functio salve(textus nomen) → textus {
    redde nomen
}
"#;

fn run_faber_stdin(args: &[&str], source: &str) -> std::process::Output {
    let mut command = std::process::Command::new(crate::commands::format_test::faber_binary());
    command
        .args(args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = command.spawn().expect("spawn faber");
    {
        use std::io::Write;
        let mut stdin = child.stdin.take().expect("stdin pipe");
        stdin
            .write_all(source.as_bytes())
            .expect("write stdin source");
    }
    child.wait_with_output().expect("run faber")
}

fn json_row<'a>(rows: &'a [serde_json::Value], name: &str) -> &'a serde_json::Value {
    rows.iter()
        .find(|row| row["name"] == name)
        .unwrap_or_else(|| panic!("missing JSON row for {name}: {rows:#?}"))
}

/// ALA-3 pin: `check --air --json` emits one machine-readable object per row
/// (schema_version 2, all four verdict labels including both admissible
/// census tiers, byte spans, via-callee attribution, annotated flag, note),
/// and keeps plain-check exit parity.
#[test]
#[ignore = "toolchain test: spawns cc, rustc, xcrun; run with scripta/toolchain-tests"]
fn check_air_json_machine_rows_are_versioned_and_complete() {
    let output = run_faber_stdin(&["check", "--air", "--json", "-"], ALL_FOUR_VERDICTS);
    let stdout = String::from_utf8_lossy(&output.stdout);

    let rows = stdout
        .lines()
        .map(serde_json::from_str::<serde_json::Value>)
        .collect::<Result<Vec<_>, _>>()
        .unwrap_or_else(|err| panic!("each stdout line must be one JSON object:\n{stdout}\n{err}"));
    assert_eq!(rows.len(), 5, "one row per top-level function:\n{stdout}");

    for row in &rows {
        assert_eq!(
            row["schema_version"], 2,
            "rows are versioned from day one:\n{row}"
        );
        let mut keys = row
            .as_object()
            .expect("every row is a JSON object")
            .keys()
            .map(|key| key.as_str())
            .collect::<Vec<_>>();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "annotated",
                "name",
                "note",
                "reasons",
                "schema_version",
                "verdict"
            ],
            "the v2 key set is unchanged from v1:\n{row}"
        );
    }

    let kernel = json_row(&rows, "computus_purus");
    assert_eq!(kernel["verdict"], "ADMISSIBLE-KERNEL");
    assert_eq!(kernel["annotated"], true);
    assert_eq!(kernel["reasons"], serde_json::json!([]));
    assert_eq!(kernel["note"], serde_json::Value::Null);

    let admissible = json_row(&rows, "computus_gyrum");
    assert_eq!(admissible["verdict"], "ADMISSIBLE-ONE-AWAY");
    assert_eq!(admissible["annotated"], false);
    assert_eq!(admissible["reasons"], serde_json::json!([]));
    assert_eq!(
        admissible["note"],
        format!(
            "itera ab unrolls (budget {})",
            radix::module::semantic::passes::air_unroll::UNROLL_BUDGET
        )
    );

    let reject = json_row(&rows, "impura");
    assert_eq!(reject["verdict"], "WOULD-REJECT");
    assert_eq!(reject["annotated"], false);
    assert_eq!(reject["note"], serde_json::Value::Null);
    let reasons = reject["reasons"].as_array().expect("reasons array");
    assert!(
        reasons
            .iter()
            .any(|reason| { reason["rule"] == "mutable_varia" && reason["via_callee"] == false })
    );
    assert!(
        reasons
            .iter()
            .any(|reason| reason["rule"] == "assignment_mutation")
    );
    for reason in reasons {
        assert!(
            reason["span"]["start"].is_u64() && reason["span"]["end"].is_u64(),
            "reasons carry byte spans:\n{reason}"
        );
        assert!(reason.get("via_callee").is_some());
    }

    let caller = json_row(&rows, "caller");
    assert_eq!(caller["verdict"], "WOULD-REJECT");
    let closure = caller["reasons"]
        .as_array()
        .expect("caller reasons")
        .iter()
        .find(|reason| reason["via_callee"] == true)
        .expect("callee-closure blocker reason");
    assert_eq!(closure["rule"], "blocked by callee `impura`: mutable_varia");

    let not_target = json_row(&rows, "salve");
    assert_eq!(not_target["verdict"], "NOT-A-TARGET");
    assert_eq!(not_target["reasons"], serde_json::json!([]));
    assert_eq!(
        not_target["note"],
        "no numeric/tensor input or output — nothing to differentiate"
    );

    assert!(
        !stdout.contains("air lane advisory report"),
        "machine rows must not carry the human header:\n{stdout}"
    );

    let plain = run_faber_stdin(&["check", "-"], ALL_FOUR_VERDICTS);
    assert_eq!(
        plain.status.code(),
        output.status.code(),
        "--json rows keep plain-check exit parity"
    );
}

/// Machine rows require a selected advisory report.
#[test]
fn cli_rejects_check_json_without_a_report() {
    let error = Cli::try_parse_from(["faber", "check", "--json"])
        .expect_err("--json requires an advisory report");
    let rendered = error.to_string();
    assert!(
        rendered.contains("--air"),
        "the rejection must name the required --air flag:\n{rendered}"
    );
}

#[test]
fn test_timeout_flag_parses_seconds() {
    let cli = Cli::try_parse_from(["faber", "test", "--test-timeout", "30"]).expect("parse flag");
    let Some(crate::cli::Command::Test(args)) = cli.command else {
        panic!("expected test subcommand");
    };
    assert_eq!(args.test_timeout, Some(30));
}

#[test]
fn test_timeout_zero_is_rejected_fail_closed() {
    let err =
        Cli::try_parse_from(["faber", "test", "--test-timeout", "0"]).expect_err("0 rejected");
    let rendered = err.to_string();
    assert!(
        rendered.contains("positive"),
        "zero timeout must be rejected fail-closed: {rendered}"
    );
}

#[test]
fn test_jobs_flag_parses_short_long_and_default() {
    let default_cli = Cli::try_parse_from(["faber", "test"]).expect("parse default");
    let Some(crate::cli::Command::Test(default_args)) = default_cli.command else {
        panic!("expected test subcommand");
    };
    assert_eq!(default_args.jobs, None);

    let serial_cli = Cli::try_parse_from(["faber", "test", "-j", "1"]).expect("parse -j 1");
    let Some(crate::cli::Command::Test(serial_args)) = serial_cli.command else {
        panic!("expected test subcommand");
    };
    assert_eq!(serial_args.jobs, Some(1));

    let wide_cli = Cli::try_parse_from(["faber", "test", "--jobs", "12"]).expect("parse --jobs 12");
    let Some(crate::cli::Command::Test(wide_args)) = wide_cli.command else {
        panic!("expected test subcommand");
    };
    assert_eq!(wide_args.jobs, Some(12));
}

#[test]
fn test_jobs_zero_is_rejected_fail_closed() {
    let err = Cli::try_parse_from(["faber", "test", "--jobs", "0"]).expect_err("0 rejected");
    let rendered = err.to_string();
    assert!(
        rendered.contains("positive"),
        "zero --jobs must be rejected fail-closed: {rendered}"
    );
}

#[test]
fn manifest_build_target_vocabulary_matches_the_cli() {
    // design note: the manifest's `[build] target` vocabulary is exactly the CLI's
    // `-t` vocabulary over canonical spellings (builtin variants plus retired
    // external-plugin targets `rust` and `wasm-text`).
    use clap::ValueEnum;
    use radix::module::codegen::Target;
    use radix::program::manifest::manifest_build_target;

    for target in Target::ALL {
        let spelling = target.to_string();
        let manifest_accepts =
            manifest_build_target(Some(&spelling), std::path::Path::new("faber.toml")).is_ok();
        let cli_accepts = FaberCliTarget::from_str(&spelling, false).is_ok()
            || target.external_emitter_plugin().is_some();
        assert!(
            manifest_accepts == cli_accepts,
            "manifest and `-t` disagree on '{spelling}': \
             manifest accepts {manifest_accepts}, `-t` accepts {cli_accepts}"
        );
    }
}

#[test]
fn cli_parses_format_width_flag() {
    let format = Cli::try_parse_from(["faber", "format", "--width", "80", "main.fab"])
        .expect("parse format --width");
    let Some(crate::cli::Command::Format(args)) = format.command else {
        panic!("expected format subcommand");
    };
    assert_eq!(args.width, Some(80));
    let none = Cli::try_parse_from(["faber", "format", "main.fab"]).expect("parse format");
    let Some(crate::cli::Command::Format(args)) = none.command else {
        panic!("expected format subcommand");
    };
    assert_eq!(args.width, None, "no built-in default width");
    for bad in ["0", "-3", "wide", "4294967296"] {
        assert!(
            Cli::try_parse_from(["faber", "format", "--width", bad, "main.fab"]).is_err(),
            "--width {bad} must be rejected"
        );
    }
}

#[test]
fn format_help_documents_width() {
    let mut command = Cli::command();
    let help = command
        .find_subcommand_mut("format")
        .expect("format subcommand")
        .render_long_help()
        .to_string();
    let words = help.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(words.contains("--width <N>"), "{help}");
    assert!(words.contains("[format] width"), "{help}");
    assert!(words.contains("with neither set nothing wraps"), "{help}");
}

#[test]
fn cli_parses_format_style_flags_and_rejects_conflict() {
    let default = Cli::try_parse_from(["faber", "format", "main.fab"]).expect("parse default");
    let Some(crate::cli::Command::Format(args)) = default.command else {
        panic!("expected format subcommand");
    };
    assert!(!args.canonical && !args.compact && !args.common);

    let canonical = Cli::try_parse_from(["faber", "format", "--canonical", "--write", "main.fab"])
        .expect("parse --canonical");
    let Some(crate::cli::Command::Format(args)) = canonical.command else {
        panic!("expected format subcommand");
    };
    assert!(args.canonical && !args.compact && !args.common && args.write);

    let compact = Cli::try_parse_from(["faber", "format", "--compact", "--stdout", "main.fab"])
        .expect("parse --compact");
    let Some(crate::cli::Command::Format(args)) = compact.command else {
        panic!("expected format subcommand");
    };
    assert!(args.compact && !args.canonical && !args.common && args.stdout);

    let common = Cli::try_parse_from(["faber", "format", "--common", "--stdout", "main.fab"])
        .expect("parse --common");
    let Some(crate::cli::Command::Format(args)) = common.command else {
        panic!("expected format subcommand");
    };
    assert!(args.common && !args.canonical && !args.compact && args.stdout);

    for pair in [
        ["--canonical", "--compact"],
        ["--canonical", "--common"],
        ["--compact", "--common"],
    ] {
        assert!(
            Cli::try_parse_from(["faber", "format", pair[0], pair[1], "main.fab"]).is_err(),
            "{} and {} must conflict",
            pair[0],
            pair[1]
        );
    }
}

#[test]
fn device_mode_cli_defaults_and_accepts_both_compilation_modes() {
    for command in ["check", "build", "run"] {
        for (flag, expected) in [
            (None, crate::cli::DeviceMode::Explicit),
            (
                Some("--device-mode=explicit"),
                crate::cli::DeviceMode::Explicit,
            ),
            (
                Some("--device-mode=eligible"),
                crate::cli::DeviceMode::Eligible,
            ),
        ] {
            let mut argv = vec!["faber", command, "main.fab"];
            argv.extend(flag);
            let cli = Cli::try_parse_from(argv).expect("compilation mode parses");
            let actual = match cli.command.expect("command") {
                crate::cli::Command::Check(args) => args.kernel.device_mode,
                crate::cli::Command::Build(args) => args.kernel.device_mode,
                crate::cli::Command::Run(args) => args.kernel.device_mode,
                other => panic!("unexpected command: {other:?}"),
            };
            assert_eq!(actual, expected, "{command} {flag:?}");
            assert_eq!(
                actual.to_compiler() == radix::module::driver::DeviceMode::Eligible,
                expected == crate::cli::DeviceMode::Eligible
            );
        }
        let error = Cli::try_parse_from(["faber", command, "main.fab", "--device-mode=auto"])
            .expect_err("backend selection is not compilation policy");
        assert_eq!(error.kind(), clap::error::ErrorKind::InvalidValue);
    }
}

#[test]
fn device_eligibility_json_cli_accepts_device_and_preserves_air_exclusion() {
    let cli = Cli::try_parse_from(["faber", "check", "main.fab", "--device=cpu", "--json"])
        .expect("device report JSON parses");
    let Some(crate::cli::Command::Check(args)) = cli.command else {
        panic!("check");
    };
    assert!(args.json);
    assert!(args.device.is_some());
    let error = Cli::try_parse_from([
        "faber",
        "check",
        "main.fab",
        "--device=cpu",
        "--air",
        "--json",
    ])
    .expect_err("one advisory report per invocation");
    assert_eq!(error.kind(), clap::error::ErrorKind::ArgumentConflict);
}

#[test]
fn device_eligibility_removed_image_runner_is_rejected() {
    let error = Cli::try_parse_from([
        "faber",
        "__fmir-run",
        "program.fmir",
        "--device-mode=eligible",
    ])
    .expect_err("the hidden fmir runner is gone");
    assert_eq!(error.kind(), clap::error::ErrorKind::UnknownArgument);
}

#[test]
fn corpus_subcommands_and_shorthand_compat_parse() {
    let list = Cli::try_parse_from([
        "faber",
        "corpus",
        "list",
        "--category",
        "arithmetic",
        "--json",
    ])
    .expect("parse corpus list");
    assert!(matches!(
        list.command,
        Some(crate::cli::Command::Corpus(crate::cli::CorpusArgs {
            command: Some(crate::cli::CorpusCommand::List(_)),
            ..
        }))
    ));

    let search = Cli::try_parse_from([
        "faber",
        "corpus",
        "search",
        "string",
        "split",
        "--diagnostic",
        "E0992",
    ])
    .expect("parse corpus search without shell quotes");
    let Some(crate::cli::Command::Corpus(crate::cli::CorpusArgs {
        command: Some(crate::cli::CorpusCommand::Search(args)),
        ..
    })) = search.command
    else {
        panic!("corpus search");
    };
    assert_eq!(args.query, ["string", "split"]);
    assert_eq!(args.filter.diagnostic.as_deref(), Some("E0992"));

    let no_query = Cli::try_parse_from(["faber", "corpus", "search", "--json"])
        .expect("parse corpus search without a query");
    let Some(crate::cli::Command::Corpus(crate::cli::CorpusArgs {
        command: Some(crate::cli::CorpusCommand::Search(args)),
        ..
    })) = no_query.command
    else {
        panic!("corpus search without a query");
    };
    assert!(args.query.is_empty());

    let show = Cli::try_parse_from(["faber", "corpus", "show", "verbum-01", "--locale", "la"])
        .expect("parse corpus show");
    assert!(matches!(
        show.command,
        Some(crate::cli::Command::Corpus(crate::cli::CorpusArgs {
            command: Some(crate::cli::CorpusCommand::Show(_)),
            ..
        }))
    ));

    let emit = Cli::try_parse_from(["faber", "corpus", "emit", "verbum-01", "-t", "c"])
        .expect("parse corpus emit");
    assert!(matches!(
        emit.command,
        Some(crate::cli::Command::Corpus(crate::cli::CorpusArgs {
            command: Some(crate::cli::CorpusCommand::Emit(_)),
            ..
        }))
    ));

    let run_default = Cli::try_parse_from(["faber", "corpus", "run", "--target", "interpreter"])
        .expect("parse corpus run without path");
    assert!(matches!(
        run_default.command,
        Some(crate::cli::Command::Corpus(crate::cli::CorpusArgs {
            command: Some(crate::cli::CorpusCommand::Run(_)),
            ..
        }))
    ));

    let shorthand_no_path = Cli::try_parse_from(["faber", "corpus", "--target", "clif-jit"])
        .expect("parse corpus shorthand without path");
    assert!(matches!(
        shorthand_no_path.command,
        Some(crate::cli::Command::Corpus(crate::cli::CorpusArgs {
            command: None,
            ..
        }))
    ));
}

#[test]
fn cli_external_emit_preserves_option_values_and_stdin() {
    let cli = Cli::try_parse_from([
        "faber",
        "emit",
        "-o",
        "output.bin",
        "--locale",
        "en",
        "--target=third-party",
        "-",
    ])
    .expect("parse external emit");
    let Some(crate::cli::Command::Emit(args)) = cli.command else {
        panic!("expected emit")
    };
    assert_eq!(args.target, "third-party");
    assert_eq!(args.output, Some(std::path::PathBuf::from("output.bin")));
    assert_eq!(args.source.locale.as_deref(), Some("en"));
    assert_eq!(args.input, ["-"]);
}

#[test]
fn init_help_shows_in_place_and_named_examples() {
    let mut command = Cli::command();
    let init = command.find_subcommand_mut("init").expect("init command");
    let help = init.render_long_help().to_string();
    assert!(help.contains("faber init hello"), "{help}");
    assert!(help.contains("faber init ."), "{help}");
}

#[test]
fn init_refuses_to_overwrite_starter_test() {
    let dir = tempfile::tempdir().expect("temp directory");
    std::fs::create_dir(dir.path().join("src")).unwrap();
    std::fs::write(dir.path().join("src/main.proba"), "existing").unwrap();
    assert!(crate::commands::init::scaffold(dir.path(), "demo").is_err());
    assert_eq!(
        std::fs::read_to_string(dir.path().join("src/main.proba")).unwrap(),
        "existing"
    );
    assert!(!dir.path().join("faber.toml").exists());
}

#[test]
fn cli_explain_path_accepts_paths_and_json_and_conflicts_with_term_modes() {
    let parsed = Cli::try_parse_from([
        "faber",
        "explain",
        "--path",
        "src/a.fab",
        "--path",
        "src/sub/",
        "--json",
    ])
    .expect("parse explain --path --json");
    let Some(crate::cli::Command::Explain(args)) = parsed.command else {
        panic!("expected explain subcommand");
    };
    assert!(args.json);
    assert_eq!(
        args.path,
        vec![
            std::path::PathBuf::from("src/a.fab"),
            std::path::PathBuf::from("src/sub/"),
        ]
    );
    assert!(args.term.is_empty());

    // Conflicts with builtin lookup modes and locale flags.
    assert!(Cli::try_parse_from(["faber", "explain", "--path", "a.fab", "fn"]).is_err());
    assert!(Cli::try_parse_from(["faber", "explain", "--path", "a.fab", "--list"]).is_err());
    assert!(
        Cli::try_parse_from(["faber", "explain", "--path", "a.fab", "--locale", "la"]).is_err()
    );
    assert!(
        Cli::try_parse_from([
            "faber",
            "explain",
            "--path",
            "a.fab",
            "--grammar",
            "capta_expr"
        ])
        .is_err()
    );
}

#[test]
fn cli_explain_grammar_accepts_locale_and_json_and_conflicts_with_other_modes() {
    let parsed = Cli::try_parse_from([
        "faber",
        "explain",
        "--grammar",
        "capta_expr",
        "--locale",
        "la",
        "--json",
    ])
    .expect("parse explain --grammar");
    let Some(crate::cli::Command::Explain(args)) = parsed.command else {
        panic!("expected explain subcommand");
    };
    assert_eq!(args.grammar.as_deref(), Some("capta_expr"));
    assert_eq!(args.locale.as_deref(), Some("la"));
    assert!(args.json);

    assert!(Cli::try_parse_from(["faber", "explain", "--grammar", "capta_expr", "fn"]).is_err());
    assert!(
        Cli::try_parse_from(["faber", "explain", "--grammar", "capta_expr", "--list"]).is_err()
    );
}

#[test]
fn cli_explain_export_accepts_locale_and_json_and_conflicts_with_other_modes() {
    let bare =
        Cli::try_parse_from(["faber", "explain", "--export"]).expect("parse explain --export");
    let Some(crate::cli::Command::Explain(bare_args)) = bare.command else {
        panic!("expected explain subcommand");
    };
    assert!(bare_args.export);
    assert!(!bare_args.json);

    let localized =
        Cli::try_parse_from(["faber", "explain", "--export", "--locale", "en", "--json"])
            .expect("parse explain --export --locale en --json");
    let Some(crate::cli::Command::Explain(args)) = localized.command else {
        panic!("expected explain subcommand");
    };
    assert!(args.export);
    assert_eq!(args.locale.as_deref(), Some("en"));
    assert!(args.json);

    assert!(Cli::try_parse_from(["faber", "explain", "--export", "fn"]).is_err());
    assert!(Cli::try_parse_from(["faber", "explain", "--export", "--list"]).is_err());
    assert!(Cli::try_parse_from(["faber", "explain", "--export", "--path", "a.fab"]).is_err());
}

#[test]
fn run_help_describes_direct_cuda_ptx_lowering_and_amd_clang_toolchain() {
    let mut command = Cli::command();
    let root_help = command.render_long_help().to_string();
    assert!(
        !root_help.contains("clang NVPTX"),
        "root help must not claim CUDA requires clang NVPTX:\n{root_help}"
    );
    assert!(
        root_help.contains("direct KIR-to-PTX"),
        "root help must describe direct KIR-to-PTX on CUDA:\n{root_help}"
    );

    let run_help = command
        .find_subcommand_mut("run")
        .expect("run subcommand")
        .render_long_help()
        .to_string();
    let words = run_help.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        !words.contains("`clang` with the NVPTX target"),
        "run --help must not claim CUDA requires clang with the NVPTX target:\n{run_help}"
    );
    assert!(
        words.contains("`libcuda`, loaded at run time"),
        "run --help must name libcuda for CUDA:\n{run_help}"
    );
    assert!(
        words.contains("PTX image lowered directly from KIR"),
        "run --help must describe direct KIR-to-PTX lowering on CUDA:\n{run_help}"
    );
    assert!(
        words.contains("no `clang` required"),
        "run --help must state CUDA needs no clang:\n{run_help}"
    );
    assert!(
        words.contains("`clang` with the AMDGPU target and `ld.lld`"),
        "run --help must document clang and ld.lld for AMD:\n{run_help}"
    );
}
