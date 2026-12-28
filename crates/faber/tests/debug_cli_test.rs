//! Process-level coverage for the `faber debug` namespace and retired top-level phase aliases.

use std::process::{Command, Output};

fn faber() -> String {
    std::env::var("CARGO_BIN_EXE_faber-bare").expect("cargo supplies the faber test binary path")
}

fn run(args: &[&str]) -> Output {
    Command::new(faber())
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("failed to run faber {args:?}: {error}"))
}

#[test]
fn debug_phase_commands_execute_and_retired_top_level_spellings_fail() {
    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let source = directory.path().join("main.fab");
    std::fs::write(&source, "main {\n    print 1\n}\n").expect("write source fixture");
    let source_path = source.to_str().expect("UTF-8 temp path");

    for subcommand in ["lex", "parse", "hir", "air", "mir", "cli-ir"] {
        let output = run(&["debug", subcommand, source_path]);
        assert!(
            output.status.success(),
            "faber debug {subcommand} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !output.stdout.is_empty(),
            "faber debug {subcommand} produced no inspection output"
        );

        let retired = run(&[subcommand, source_path]);
        assert!(
            !retired.status.success(),
            "retired top-level `faber {subcommand}` must be rejected"
        );
    }

    for retired_cmd in [
        "fac-batch-codemod",
        "field-modifier-codemod",
        "range-word-codemod",
        "check-library",
        "verify-library",
    ] {
        let retired = run(&[retired_cmd, "--help"]);
        assert!(
            !retired.status.success(),
            "retired command `faber {retired_cmd}` must be rejected"
        );
    }
}

#[test]
fn debug_abi_renders_json_and_rust_to_stdout_or_file() {
    let json = run(&["debug", "abi", "--format", "json"]);
    assert!(
        json.status.success(),
        "faber debug abi failed: {}",
        String::from_utf8_lossy(&json.stderr)
    );
    assert!(String::from_utf8_lossy(&json.stdout).contains("abi_version"));

    let directory = tempfile::tempdir().expect("temporary ABI output directory");
    let path = directory.path().join("abi.rs");
    let rust = run(&[
        "debug",
        "abi",
        "--format",
        "rust",
        "-o",
        path.to_str().expect("UTF-8 output path"),
    ]);
    assert!(
        rust.status.success(),
        "faber debug abi --format rust failed: {}",
        String::from_utf8_lossy(&rust.stderr)
    );
    let text = std::fs::read_to_string(path).expect("ABI Rust output");
    assert!(
        text.contains("pub const"),
        "unexpected ABI Rust output: {text}"
    );
}

#[test]
fn root_help_lists_debug_and_hides_retired_low_level_names() {
    let output = run(&["--help"]);
    assert!(output.status.success());
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(
        help.contains("Developer tools"),
        "missing developer-tools block:\n{help}"
    );
    assert!(
        !help.contains("hidden from the main command list"),
        "after-help must not describe `faber debug` as hidden:\n{help}"
    );
    assert!(help.contains("faber debug"));
    let commands = help.split("LLM Guidance:").next().unwrap_or(&help);
    assert!(
        commands
            .lines()
            .any(|line| line.split_whitespace().next() == Some("debug")),
        "root help must list `debug` command:\n{commands}"
    );
    for retired in ["lex", "parse", "hir", "air", "mir", "cli-ir"] {
        assert!(
            !commands
                .lines()
                .any(|line| line.split_whitespace().next() == Some(retired)),
            "root help lists retired command {retired}:\n{commands}"
        );
    }
}

#[test]
fn debug_help_lists_all_debug_commands() {
    let output = run(&["debug", "--help"]);
    assert!(
        output.status.success(),
        "faber debug --help failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let help = String::from_utf8_lossy(&output.stdout);
    for command in [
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
            help.contains(command),
            "missing {command} in debug help:\n{help}"
        );
    }
}

#[cfg(feature = "device")]
#[test]
fn debug_air_prints_primal_graphs_and_backward_companions() {
    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let source = directory.path().join("air_module.fab");
    std::fs::write(
        &source,
        r#"@ faber { lane = "air" }
fn scale(tf32[2] x) → tf32[2] {
    return x + x
}

@ faber { lane = "air" }
@ faber backward "loss_bwd"
fn loss(tf32[2] x) → f32 {
    return scale(x).sum()
}

main {
    let tf32[2] x ← [1.0, 2.0] ↦ tf32[2]
    let _ grads ← loss_bwd(x, 1.0)
    print 999999
}
"#,
    )
    .expect("write AIR fixture");
    let source_path = source.to_str().expect("UTF-8 temp path");

    let output = run(&["debug", "air", source_path]);
    assert!(
        output.status.success(),
        "faber debug air failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
    assert!(stdout.contains("; primal graphs\n"), "{stdout}");
    assert!(stdout.contains("air fn scale ("), "{stdout}");
    assert!(stdout.contains("air fn loss ("), "{stdout}");
    assert!(stdout.contains("; backward companions\n"), "{stdout}");
    assert!(stdout.contains("air fn loss_bwd ("), "{stdout}");
    assert!(stdout.contains("; callee companions\n"), "{stdout}");
    assert!(
        !stdout.contains("999999"),
        "faber debug air must inspect without executing main:\n{stdout}"
    );
}

#[test]
fn debug_hir_help_matches_output_formats() {
    for args in [
        &["--help"][..],
        &["debug", "--help"],
        &["debug", "hir", "--help"],
    ] {
        let output = run(args);
        assert!(output.status.success());
        let help = String::from_utf8(output.stdout).expect("UTF-8 help");
        if args.len() == 2 {
            assert!(
                help.contains("Inspect HIR from source or a loaded artifact"),
                "{help}"
            );
        } else {
            assert!(
                help.contains("canonical S-expression with `hir-fhir`, otherwise JSON"),
                "{help}"
            );
            assert!(
                help.contains("JSON") && help.contains("requires `hir-fhir`"),
                "{help}"
            );
        }
    }

    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let source = directory.path().join("main.fab");
    std::fs::write(&source, "main { print 1 }\n").expect("write source fixture");
    let output = run(&["debug", "hir", source.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    #[cfg(feature = "hir-fhir")]
    assert!(output.stdout.starts_with(b"(\n  artifact\n"));
    #[cfg(not(feature = "hir-fhir"))]
    serde_json::from_slice::<serde_json::Value>(&output.stdout).expect("source inspection JSON");

    let document = directory.path().join("artifact.fab");
    #[cfg(feature = "hir-fhir")]
    {
        let fixture = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/hir_artifact/hello-world.fab"
        );
        let emitted = run(&[
            "emit",
            "-t",
            "hir",
            "--locale",
            "la",
            fixture,
            "-o",
            document.to_str().unwrap(),
        ]);
        assert!(
            emitted.status.success(),
            "{}",
            String::from_utf8_lossy(&emitted.stderr)
        );
    }
    let loaded = run(&["debug", "hir", "--load", document.to_str().unwrap()]);
    #[cfg(feature = "hir-fhir")]
    {
        assert!(
            loaded.status.success(),
            "{}",
            String::from_utf8_lossy(&loaded.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&loaded.stdout)
            .expect("loaded inspection JSON");
    }
    #[cfg(not(feature = "hir-fhir"))]
    {
        assert!(!loaded.status.success());
        assert!(String::from_utf8_lossy(&loaded.stderr).contains("hir-fhir"));
    }
}

#[test]
fn debug_parse_full_resolves_nested_symbols_and_keeps_summary_default() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let path = directory.path().join("input.fab");
    let file = path.to_str().expect("UTF-8 path");
    std::fs::write(
        &path,
        r#"+++ toml
locale = "en"

+++ faber
fn twice(signed n) → signed {
    return n * 2
}
fn label() → string {
    return "café"
}
"#,
    )
    .expect("write input");
    let summary = run(&["debug", "parse", file]);
    let full = run(&["debug", "parse", "--full", file]);
    assert!(summary.status.success() && full.status.success());
    let summary: serde_json::Value = serde_json::from_slice(&summary.stdout).expect("summary");
    let full: serde_json::Value = serde_json::from_slice(&full.stdout).expect("full AST");
    assert_eq!(summary["ast"][0]["kind"], "Func");
    assert_eq!(full["statements"], 2);

    let stdin = Command::new(faber())
        .args(["debug", "parse", "--full", "-"])
        .stdin(std::fs::File::open(&path).expect("open input for stdin"))
        .output()
        .expect("parse stdin");
    assert!(stdin.status.success());
    let stdin: serde_json::Value = serde_json::from_slice(&stdin.stdout).expect("stdin AST");
    assert_eq!(stdin["ast"], full["ast"]);

    let items = &full["ast"]["statements"];
    let twice = &items[0]["kind"]["Func"];
    assert_eq!(twice["name"]["name"], "twice");
    assert_eq!(twice["params"][0]["name"]["name"], "n");
    let expr = &twice["body"]["statements"][0]["kind"]["Return"]["value"]["kind"]["Binary"];
    assert_eq!(expr["op"], "Mul");
    assert_eq!(expr["lhs"]["kind"]["Ident"]["name"], "n");
    assert_eq!(expr["rhs"]["kind"]["Literal"]["Int"], 2);
    let label = &items[1]["kind"]["Func"]["body"]["statements"][0]["kind"]["Return"];
    assert_eq!(label["value"]["kind"]["Literal"]["String"], "café");
}

#[test]
fn debug_parse_full_preserves_parse_errors_and_recovered_tree() {
    let directory = tempfile::tempdir().expect("fixture directory");
    let path = directory.path().join("invalid.fab");
    let file = path.to_str().expect("UTF-8 path");
    std::fs::write(&path, "fn kept() {}\nfn broken(\n").expect("write input");
    let summary = run(&["debug", "parse", file]);
    let full = run(&["debug", "parse", "--full", file]);
    assert_eq!(full.status.code(), Some(65));
    assert_eq!(summary.status, full.status);
    let summary: serde_json::Value = serde_json::from_slice(&summary.stdout).expect("summary");
    let full: serde_json::Value = serde_json::from_slice(&full.stdout).expect("full AST");
    assert_eq!(full["success"], false);
    assert_eq!(full["errors"], summary["errors"]);
    assert_eq!(
        full["ast"]["statements"][0]["kind"]["Func"]["name"]["name"],
        "kept"
    );
}
