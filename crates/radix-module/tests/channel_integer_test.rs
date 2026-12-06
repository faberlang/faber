//! Driver coverage for channel replies converted to integer destinations.

#[test]
fn channel_integer_emits_destination_bounds_and_recovery() {
    let source = r#"
main {
    let i8 narrow ← call 'runtime:echo' (128.5) ↦ i8 ⊥ 42
    let u8 unsigned ← call 'runtime:echo' ("256") ↦ u8 ⊥ 7
    let float source ← 128.0
    let i8 integral_float ← call 'runtime:echo' (source) ↦ i8 ⊥ 42
    let i8 integral_literal ← call 'runtime:echo' (128.0) ↦ i8 ⊥ 42
    let int ordinary ← call 'runtime:echo' ("10") ↦ int
    let int parsed ← "12\n" ↦ int ⊥ 13
    let i32 hex_parsed ← "ff\n" ↦ i32 via hex ⊥ 13
    let d64 decimal ← "1e2\n" ↦ d64 ⊥ 0.0
    print decimal
    print hex_parsed
    print parsed
    print integral_float
    print integral_literal
    print narrow
    print unsigned
    print ordinary
}
"#;
    let result = radix_module::program::compile_cli_source(
        "channel-integer.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(
        output
            .code
            .contains(r"/^([+-]?)([0-9]+)(?![\s\S])/.exec(__t)"),
        "{}",
        output.code
    );
    assert!(
        output
            .code
            .contains(r"/^([+-]?)([0-9a-fA-F]+)(?![\s\S])/.exec(__t)"),
        "{}",
        output.code
    );
    assert!(output.code.contains("128, dup.duplicate, true"), "{}", output.code);
    assert!(output.code.contains("l_source, dup.duplicate, true"), "{}", output.code);
    assert!(output.code.contains("\"256\", dup.duplicate)"), "{}", output.code);
    assert!(output.code.contains(".materializeInteger(-128n, 127n, 42)"), "{}", output.code);
    assert!(output.code.contains(".materializeInteger(0n, 255n, 7)"), "{}", output.code);
    assert!(
        output
            .code
            .contains(".materializeInteger(-9223372036854775808n, 9223372036854775807n"),
        "{}",
        output.code
    );
}

#[test]
fn channel_integer_corpus_narrowing_emits_checked_materialization() {
    let source = include_str!("../../../corpus/behavior/narrowing-conversio/channel-integer-narrow-trap/main.fab");
    let result = radix_module::program::compile_cli_source(
        "channel-integer-narrow-trap.fab",
        source,
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(output.code.contains(".materializeInteger(-128n, 127n)"), "{}", output.code);
}

#[cfg(feature = "mir-clif")]
#[test]
fn channel_integer_corpus_narrowing_compiles_to_clif() {
    use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
    use radix_module::{ClifEngine, Output, Target};
    let source = include_str!("../../../corpus/behavior/narrowing-conversio/channel-integer-narrow-trap/main.fab");
    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
    );
    let result = compile(&session, "channel-integer.fab", source, ModuleCompileRequest::default());
    assert!(matches!(result.output, Some(Output::ClifJit(_))), "{:?}", result.diagnostics);
}

#[cfg(feature = "mir-clif")]
#[test]
fn channel_integer_float_opener_compiles_to_clif() {
    use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
    use radix_module::{ClifEngine, Output, Target};
    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
    );
    let source =
        "main { let float source ← 128.0\n let i8 result ← call 'runtime:echo' (source) ↦ i8 ⊥ 42\n print result }";
    let result = compile(&session, "channel-float.fab", source, ModuleCompileRequest::default());
    assert!(matches!(result.output, Some(Output::ClifJit(_))), "{:?}", result.diagnostics);
}

#[test]
#[ignore = "toolchain test: spawns node; run with scripta/toolchain-tests"]
fn channel_integer_typescript_traps_and_recovers() {
    let runtime = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../runtime/typescript/index.ts")
        .canonicalize()
        .expect("TypeScript runtime");
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/channel-integer-test");
    std::fs::create_dir_all(&dir).unwrap();
    let cases = [
        (
            "i8",
            "128.5",
            "",
            65,
            "",
            "error: float to integer conversion out of range\n",
            false,
        ),
        (
            "i8",
            "128.0",
            "",
            65,
            "",
            "error: float to integer conversion out of range\n",
            false,
        ),
        ("i8", "128.0", " ⊥ 42", 0, "42\n", "", false),
        ("i8", "127.0", "", 0, "127\n", "", false),
        ("i8", "128", "", 65, "", "error: integer conversion out of range\n", false),
        (
            "u8",
            "\"256\"",
            "",
            65,
            "",
            "error: text to integer conversion out of range\n",
            false,
        ),
        (
            "int",
            "\"invalid\"",
            "",
            65,
            "",
            "error: text to integer conversion failed\n",
            false,
        ),
        (
            "int",
            "\"12\\n\"",
            "",
            65,
            "",
            "error: text to integer conversion failed\n",
            false,
        ),
        ("int", "\"12\\n\"", " ⊥ 42", 0, "42\n", "", false),
        (
            "int",
            "\"12\\n\"",
            "",
            65,
            "",
            "error: text to integer conversion failed\n",
            true,
        ),
        ("int", "\"12\\n\"", " ⊥ 42", 0, "42\n", "", true),
        (
            "d64",
            "\"1e2\\n\"",
            "",
            65,
            "",
            "error: text to integer conversion failed\n",
            true,
        ),
        ("i8", "128.5", " ⊥ 42", 0, "42\n", "", false),
        ("u8", "\"255\"", "", 0, "255\n", "", false),
    ];
    for (index, (ty, value, recovery, status, stdout, stderr, direct)) in cases.iter().enumerate() {
        let operand = if *direct {
            value.to_string()
        } else {
            format!("call 'runtime:echo' ({value})")
        };
        let source = format!("main {{ let {ty} result ← {operand} ↦ {ty}{recovery}\n print result }}");
        let result = radix_module::program::compile_cli_source(
            "channel-integer.fab",
            &source,
            radix_module::codegen::Target::HirTypeScript,
        );
        let Some(radix_module::Output::TypeScript(output)) = result.output else {
            panic!("TypeScript compilation failed: {:?}", result.diagnostics);
        };
        let code = output
            .code
            .replace("\"@faber/runtime\"", &format!("\"file://{}\"", runtime.display()));
        let file = dir.join(format!("{}-{index}.ts", std::process::id()));
        std::fs::write(&file, code).unwrap();
        let output = std::process::Command::new("node")
            .arg(&file)
            .output()
            .expect("node");
        std::fs::remove_file(file).unwrap();
        assert_eq!(
            output.status.code(),
            Some(*status),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout), *stdout);
        assert_eq!(String::from_utf8_lossy(&output.stderr), *stderr);
    }
}

#[cfg(feature = "mir-clif")]
#[test]
#[ignore = "toolchain test: spawns the test executable; run with scripta/toolchain-tests"]
fn channel_integer_clif_traps_and_recovers() {
    use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
    use radix_module::{ClifEngine, Output, Target};
    use std::io::Write;
    const CHILD: &str = "RADIX_CHANNEL_INTEGER_CLIF_CHILD";
    let cases = [
        ("trap", "i8", "128", "", 65, "", "error: integer conversion out of range\n"),
        ("recovery", "i8", "128", " ⊥ 42", 0, "42\n", ""),
        ("narrow-success", "i8", "127", "", 0, "127\n", ""),
        ("ordinary-success", "int", "300", "", 0, "300\n", ""),
    ];
    if let Ok(selected) = std::env::var(CHILD) {
        let (_, ty, value, recovery, ..) = cases.iter().find(|case| case.0 == selected).unwrap();
        let source = format!(
            "main {{ let int source ← {value}\n let {ty} result ← call 'runtime:echo' (source) ↦ {ty}{recovery}\n print result }}"
        );
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "channel-integer.fab", &source, ModuleCompileRequest::default());
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("CLIF: {:?}", result.diagnostics)
        };
        println!("PROGRAM_START");
        std::io::stdout().flush().unwrap();
        faber_cli::package::run_image_or_refuse(|| Ok(output.program));
    }
    for (name, _, _, _, status, expected_stdout, expected_stderr) in cases {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "channel_integer_test::channel_integer_clif_traps_and_recovers",
                "--ignored",
                "--nocapture",
            ])
            .env(CHILD, name)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let (_, stdout) = stdout
            .split_once("PROGRAM_START\n")
            .expect("program started");
        assert_eq!(
            output.status.code(),
            Some(status),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(stdout, expected_stdout, "{name}");
        assert_eq!(String::from_utf8_lossy(&output.stderr), expected_stderr, "{name}");
    }
}
