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
    assert!(
        output
            .code
            .contains(".materializeInteger(-128n, 127n, 42))"),
        "{}",
        output.code
    );
    assert!(output.code.contains(".materializeInteger(0n, 255n, 7))"), "{}", output.code);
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

const FLOAT_REPLY_TRAP: &str = include_str!("../../../corpus/behavior/ad-serve/integral-float-reply-trap/main.fab");
const OPTIONAL_FLOAT_REPLY_TRAP: &str =
    include_str!("../../../corpus/behavior/ad-serve/optional-float-reply-trap/main.fab");
const FLOAT_REPLY_RECOVERY: &str =
    include_str!("../../../corpus/behavior/ad-serve/integral-float-reply-recovery/main.fab");
const UNION_FLOAT_REPLY_TRAP: &str = include_str!("../../../corpus/behavior/ad-serve/union-float-reply-trap/main.fab");
const UNION_FLOAT_REPLY_RECOVERY: &str =
    include_str!("../../../corpus/behavior/ad-serve/union-float-reply-recovery/main.fab");

fn channel_integer_mixed_numeric_reply_source() -> String {
    UNION_FLOAT_REPLY_TRAP
        .replace("float ∪ string", "float ∪ int")
        .replace("value ≺ 0 then return \"127\"", "value ≻ 0 then return value")
}

#[test]
fn channel_integer_typescript_only_marks_unambiguous_union_numbers() {
    for (source, marks_float) in [
        (UNION_FLOAT_REPLY_TRAP, true),
        (UNION_FLOAT_REPLY_RECOVERY, true),
        (&channel_integer_mixed_numeric_reply_source(), false),
    ] {
        let result = radix_module::program::compile_cli_source(
            "channel-union-reply.fab",
            source,
            radix_module::Target::HirTypeScript,
        );
        let Some(radix_module::Output::TypeScript(output)) = result.output else {
            panic!("TypeScript compilation failed: {:?}", result.diagnostics);
        };
        assert!(output.code.contains(".materializeInteger(-128n, 127n"), "{}", output.code);
        assert_eq!(output.code.contains("replyIsFloat: true"), marks_float, "{}", output.code);
    }
}

// CLIF does not materialize a scalar from a producer; test the cursor form on TS.
fn channel_integer_cursor_reply_source(source: &str) -> String {
    source
        .replace("fn reply(int value) → float", "fn reply(int value) generator → float")
        .replace("return value ↦ float", "yield value ↦ float")
}

#[test]
fn channel_integer_typescript_marks_typed_float_replies() {
    let cursor = channel_integer_cursor_reply_source(FLOAT_REPLY_RECOVERY);
    for (source, kind) in [
        (FLOAT_REPLY_TRAP, "sync"),
        (OPTIONAL_FLOAT_REPLY_TRAP, "sync"),
        (cursor.as_str(), "cursor"),
    ] {
        let result = radix_module::program::compile_cli_source(
            "channel-float-reply.fab",
            source,
            radix_module::codegen::Target::HirTypeScript,
        );
        let Some(radix_module::Output::TypeScript(output)) = result.output else {
            panic!("TypeScript compilation failed: {:?}", result.diagnostics);
        };
        assert!(
            output
                .code
                .contains("return Number(p_source.materializeInteger(-128n, 127n"),
            "{}",
            output.code
        );
        assert!(
            output
                .code
                .contains(&format!("kind: \"{kind}\", reply: true, replyIsFloat: true")),
            "{}",
            output.code
        );
    }
}

// The dynamic return erases the static float hint but the generated carrier retains its tag.
fn channel_integer_dynamic_reply_trap_source() -> String {
    FLOAT_REPLY_TRAP
        .replace("→ float {", "→ value {")
        .replace("return value ↦ float", "return (value ↦ float) ↦ value")
}

#[test]
fn channel_integer_typescript_boxes_dynamic_float_replies() {
    let result = radix_module::program::compile_cli_source(
        "channel-dynamic-reply.fab",
        &channel_integer_dynamic_reply_trap_source(),
        radix_module::codegen::Target::HirTypeScript,
    );
    let Some(radix_module::Output::TypeScript(output)) = result.output else {
        panic!("TypeScript compilation failed: {:?}", result.diagnostics);
    };
    assert!(output.code.contains("valor.box(\"Fractus\","), "{}", output.code);
    assert!(!output.code.contains("replyIsFloat"), "{}", output.code);
}

#[cfg(feature = "mir-sexp")]
#[test]
fn channel_integer_sexp_dispatches_float_scalar_replies() {
    // S-expression supports an ordinary integer receiver, not a narrow channel target.
    let source = FLOAT_REPLY_TRAP
        .replace("i8", "int")
        .replace("return value ↦ float", "return (value ↦ float) * 72057594037927936.0");
    let result =
        radix_module::program::compile_cli_source("channel-float-reply.fab", &source, radix_module::Target::MirSexp);
    let Some(radix_module::Output::Sexp(output)) = result.output else {
        panic!("S-expression compilation failed: {:?}", result.diagnostics);
    };
    assert!(output.code.contains("[(flonum? v)"), "{}", output.code);
    assert!(
        output
            .code
            .contains("float to integer conversion out of range"),
        "{}",
        output.code
    );
    assert!(output.code.contains("(hash-set e 'faber-exit 65)"), "{}", output.code);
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
    for source in [source, FLOAT_REPLY_TRAP, FLOAT_REPLY_RECOVERY] {
        let result = compile(&session, "channel-integer.fab", source, ModuleCompileRequest::default());
        assert!(matches!(result.output, Some(Output::ClifJit(_))), "{:?}", result.diagnostics);
    }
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
        .join("../../runtime/typescript")
        .canonicalize()
        .expect("TypeScript runtime");
    let dir = tempfile::tempdir().expect("TypeScript project");
    // Resolve the same package and subpath imports as a normal emitted program.
    let modules = dir.path().join("node_modules/@faber");
    std::fs::create_dir_all(&modules).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&runtime, modules.join("runtime")).expect("link TypeScript runtime");
    #[cfg(windows)]
    std::os::windows::fs::symlink_dir(&runtime, modules.join("runtime")).expect("link TypeScript runtime");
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
    let programs = cases
        .into_iter()
        .map(|(ty, value, recovery, status, stdout, stderr, direct)| {
            let operand = if direct {
                value.to_string()
            } else {
                format!("call 'runtime:echo' ({value})")
            };
            let source = format!("main {{ let {ty} result ← {operand} ↦ {ty}{recovery}\n print result }}");
            (source, status, stdout, stderr)
        });
    let trap = "error: float to integer conversion out of range\n";
    let route_cases = [
        (FLOAT_REPLY_TRAP.to_owned(), 65, "", trap),
        (UNION_FLOAT_REPLY_TRAP.to_owned(), 65, "", trap),
        (
            UNION_FLOAT_REPLY_TRAP
                .replace("(128)", "(-1)")
                .replace("127", "128"),
            65,
            "",
            "error: text to integer conversion out of range\n",
        ),
        (UNION_FLOAT_REPLY_RECOVERY.to_owned(), 0, "42\n126\n127\n300\n", ""),
        (
            channel_integer_mixed_numeric_reply_source(),
            65,
            "",
            "error: integer conversion out of range\n",
        ),
        (OPTIONAL_FLOAT_REPLY_TRAP.to_owned(), 65, "", trap),
        (
            OPTIONAL_FLOAT_REPLY_TRAP.replace("source ↦ i8", "source ↦ i8 ⊥ 42"),
            0,
            "42\n",
            "",
        ),
        (OPTIONAL_FLOAT_REPLY_TRAP.replace("(128)", "(127)"), 0, "127\n", ""),
        (channel_integer_dynamic_reply_trap_source(), 65, "", trap),
        (FLOAT_REPLY_RECOVERY.to_owned(), 0, "42\n127\n300\n", ""),
        (channel_integer_cursor_reply_source(FLOAT_REPLY_TRAP), 65, "", trap),
        (
            channel_integer_cursor_reply_source(FLOAT_REPLY_RECOVERY),
            0,
            "42\n127\n300\n",
            "",
        ),
    ];
    for (index, (source, status, stdout, stderr)) in programs.chain(route_cases).enumerate() {
        let result = radix_module::program::compile_cli_source(
            "channel-integer.fab",
            &source,
            radix_module::codegen::Target::HirTypeScript,
        );
        let Some(radix_module::Output::TypeScript(output)) = result.output else {
            panic!("TypeScript compilation failed: {:?}", result.diagnostics);
        };
        let file = dir.path().join(format!("case-{index}.ts"));
        std::fs::write(&file, output.code).unwrap();
        let output = std::process::Command::new("node")
            .arg(&file)
            .output()
            .expect("node");
        std::fs::remove_file(file).unwrap();
        assert_eq!(
            output.status.code(),
            Some(status),
            "case {index}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout), stdout, "case {index}");
        assert_eq!(String::from_utf8_lossy(&output.stderr), stderr, "case {index}");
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
        (
            "trap",
            "int",
            "i8",
            "128",
            "",
            65,
            "",
            "error[ERR017]: integer conversion out of range\n",
        ),
        ("recovery", "int", "i8", "128", " ⊥ 42", 0, "42\n", ""),
        ("narrow-success", "int", "i8", "127", "", 0, "127\n", ""),
        ("ordinary-success", "int", "int", "300", "", 0, "300\n", ""),
        (
            "float-trap",
            "float",
            "i8",
            "128.5",
            "",
            65,
            "",
            "error[ERR017]: float to integer conversion out of range\n",
        ),
        (
            "float-integral-trap",
            "float",
            "i8",
            "128.0",
            "",
            65,
            "",
            "error[ERR017]: float to integer conversion out of range\n",
        ),
        ("float-recovery", "float", "i8", "128.5", " ⊥ 42", 0, "42\n", ""),
        ("float-success", "float", "i8", "127.5", "", 0, "127\n", ""),
        (
            "text-range",
            "string",
            "i8",
            "\"128\"",
            "",
            65,
            "",
            "error[ERR017]: text to integer conversion out of range\n",
        ),
        (
            "text-invalid",
            "string",
            "int",
            "\"invalid\"",
            "",
            65,
            "",
            "error[ERR016]: text to integer conversion failed\n",
        ),
        ("text-recovery", "string", "i8", "\"128\"", " ⊥ 42", 0, "42\n", ""),
        ("text-success", "string", "i8", "\"127\"", "", 0, "127\n", ""),
    ];
    let mut programs = cases.into_iter().map(|(name, source_ty, ty, value, recovery, status, stdout, stderr)| {
        let source = format!(
            "main {{ let {source_ty} source ← {value}\n let {ty} result ← call 'runtime:echo' (source) ↦ {ty}{recovery}\n print result }}"
        );
        (name, source, status, stdout, stderr)
    }).chain([
        ("handler-float-integral-trap", FLOAT_REPLY_TRAP.to_owned(), 65, "", "error[ERR017]: float to integer conversion out of range\n"),
    ]);
    if let Ok(selected) = std::env::var(CHILD) {
        let (_, source, ..) = programs.find(|case| case.0 == selected).unwrap();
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
    for (name, _, status, expected_stdout, expected_stderr) in programs {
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

#[cfg(feature = "mir-clif")]
#[test]
fn channel_integer_clif_executes_success_and_recovery_in_process() {
    use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
    use radix_module::{ClifEngine, Output, Target};
    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
    );
    let echo_cases = [
        ("float", "128.5", " ⊥ 42", 42),
        ("float", "128.0", " ⊥ 42", 42),
        ("float", "127.5", "", 127),
        ("string", "\"128\"", " ⊥ 42", 42),
        ("string", "\"bad\"", " ⊥ 42", 42),
        ("string", "\"127\"", "", 127),
        ("int", "128", " ⊥ 42", 42),
        ("int", "100", "", 100),
    ];
    let echo_cases = echo_cases.into_iter().map(|(source_ty, value, recovery, expected)| {
        let source = format!(
            "fn answer() → int {{ let {source_ty} source ← {value}\n let i8 result ← call 'runtime:echo' (source) ↦ i8{recovery}\n return result }}\nmain exit answer() {{ }}"
        );
        (source, expected)
    });
    let (handlers, _) = FLOAT_REPLY_RECOVERY.split_once("\nmain {").unwrap();
    let handler_cases =
        [("narrow", 128, 42), ("narrow", 127, 127), ("ordinary", 100, 100)].map(|(materialize, value, expected)| {
            (
                format!("{handlers}\nmain exit {materialize}(call 'numbers:float' ({value})) {{ }}"),
                expected,
            )
        });
    for (source, expected) in echo_cases.chain(handler_cases) {
        let result = compile(
            &session,
            "channel-integer-execute.fab",
            &source,
            ModuleCompileRequest::default(),
        );
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("CLIF: {:?}", result.diagnostics);
        };
        let mut status = -1;
        // SAFETY: the registered host supplies the arena and keeps runtime state live while the image runs.
        unsafe {
            (radix_module::installed_clif_host_ops()
                .unwrap()
                .run_with_arena)(Vec::new(), &mut |arena| {
                status = (output.program.incipit())(arena);
            });
        }
        assert_eq!(status, expected, "{source}");
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn channel_integer_clif_refuses_unsigned_channel_targets_before_any_trap() {
    use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
    use radix_module::{ClifEngine, Target};
    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
    );
    // A narrow unsigned destination is a compile-time refusal on CLIF, not a class-65 runtime trap.
    for ty in ["u8", "u16", "u32", "u64"] {
        let source = format!("main {{ let {ty} result ← call 'runtime:echo' (\"256\") ↦ {ty} ⊥ 7\n print result }}");
        let result = compile(&session, "channel-unsigned.fab", &source, ModuleCompileRequest::default());
        assert!(result.output.is_none(), "{ty}: {:?}", result.output.map(|_| "compiled"));
        assert!(
            result
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code == Some("E1765")),
            "{ty}: {:?}",
            result.diagnostics
        );
    }
}
