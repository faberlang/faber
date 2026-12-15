#![cfg(feature = "private-tests")]
//! Diagnostic policy for the deprecated I/O forms.

use super::{Config, DiagnosticPolicy};
use crate::diagnostics::{DiagnosticId, Severity};
use crate::services::check_diagnostics_for_source_with_config;

#[test]
fn deprecated_io_rewrite_warning_denial_keeps_replacement() {
    // Compatibility deprecations remain advisory under --deny-warnings.
    // --deny-deprecated or a code-specific denial promotes the same diagnostic.
    for (policy, expected) in [
        (DiagnosticPolicy::deny_warnings(), Severity::Info),
        (DiagnosticPolicy::deny_deprecated(), Severity::Error),
        (DiagnosticPolicy::default().with_deny("W0064"), Severity::Error),
    ] {
        let config = Config::default()
            .with_latin_locale()
            .with_diagnostic_policy(policy);
        let source = "+++ toml\nlocale = \"la\"\n\n+++ faber\nincipit { nota 42 }\n";
        let result = check_diagnostics_for_source_with_config("test.fab", source, false, None, None, &config);
        assert_eq!(result.success, expected != Severity::Error, "{:?}", result.diagnostics);
        let [diagnostic] = result.diagnostics.as_slice() else {
            panic!("expected only the I/O deprecation: {:?}", result.diagnostics);
        };
        assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::IoFormDeprecated));
        assert_eq!(diagnostic.severity, expected);
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| { arg.name == "replacement" && arg.value == "console.out ⇇ \"§\\n\"(…)" })
        );
    }
}

#[cfg(feature = "mir-clif")]
#[test]
fn deprecated_io_rewrite_leading_literal_and_per_argument_bytes() {
    const CASE: &str = include_str!("../../../../corpus/behavior/deprecated-io/print-grouping/main.fab");
    const CHILD: &str = "FABER_DEPRECATED_IO_GROUPING_CHILD";
    const START: &str = "-- runtime stdout --\n";
    const END: &str = "-- end runtime stdout --\n";
    let (source, expected) = CASE.split_once("+++ text stdout\n").expect("stdout golden");
    if std::env::var_os(CHILD).is_some() {
        faber_cli::package::register_clif_runtime();
        let session = super::Session::new(
            Config::default()
                .with_target(crate::codegen::Target::MirClif)
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(
                    crate::installed_clif_runtime()
                        .expect("runtime symbols")
                        .clone(),
                )),
        );
        let result = super::compile(&session, "print-grouping.fab", source, super::ModuleCompileRequest::default());
        assert!(result.success(), "compile: {:?}", result.diagnostics);
        assert_eq!(
            result
                .diagnostics
                .iter()
                .filter(|d| d.diagnostic_id == Some(DiagnosticId::IoFormDeprecated))
                .count(),
            4,
            "one W0064 per statement: {:?}",
            result.diagnostics,
        );
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("no JIT image");
        };
        print!("{START}");
        let mut status = None;
        // SAFETY: the production host supplies the live arena expected by the JIT image.
        unsafe {
            (crate::installed_clif_host_ops()
                .expect("host ops")
                .run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((output.program.incipit())(arena.cast_mut()));
            });
        }
        print!("{END}");
        assert_eq!(status, Some(0));
        return;
    }

    // Keep libtest's own output outside the byte comparison.
    let output = std::process::Command::new(std::env::current_exe().expect("test binary"))
        .args([
            "deprecated_io_rewrite_leading_literal_and_per_argument_bytes",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run print-grouping case");
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 stdout");
    assert!(output.status.success(), "{stdout}\n{}", String::from_utf8_lossy(&output.stderr));
    let (_, runtime) = stdout.split_once(START).expect("start marker");
    let (runtime, _) = runtime.split_once(END).expect("end marker");
    assert_eq!(runtime.as_bytes(), expected.as_bytes());
}

#[test]
fn deprecated_io_rewrite_prepared_contract_and_shapes() {
    use crate::hir::{HirExpressionKind, HirItemKind, HirStatementKind};
    use crate::semantic::{Resolver, TypeTable, deprecated_io::CONSOLE, lower, passes};
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let session = super::Session::new(
        Config::default()
            .with_dev_locale_root()
            .with_resolved_locale_pack(pack.clone()),
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("inline.fab");
    let source = "main { print \"§ literal\", 42\n let _ line ← read line\n let _ all ← read\n }";
    let prepared = crate::program::prepare_program_module(&path, source, &session).unwrap();
    assert!(prepared.contract.file_interfaces.contains_key(CONSOLE));
    assert!(prepared.provider_units.get(CONSOLE).is_some());
    assert!(prepared.contract.namespace_exports.is_empty());
    let parsed = crate::parser::parse(crate::lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.success());
    let mut interner = parsed.interner;
    let program = parsed.program.unwrap();
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    passes::collect::collect(&program, &mut resolver, &mut types).unwrap();
    resolver
        .set_file_interfaces_from_snapshots(&prepared.contract.file_interfaces, &mut interner, &mut types)
        .unwrap();
    passes::resolve::resolve(&program, &mut resolver, &interner, &mut types).unwrap();
    let (lowered, diagnostics) = lower::lower(lower::LowerRequest {
        program: &program,
        resolver: &mut resolver,
        types: &mut types,
        interner: &mut interner,
        cli_program: None,
        locale_pack: Some(&pack),
        annotation_contracts: None,
    });
    assert_eq!(diagnostics.len(), 2);
    let entry = lowered.hir.entry.unwrap();
    let HirStatementKind::Expr(copy) = &entry.statements[0].kind else {
        panic!("output statement")
    };
    let HirExpressionKind::CopyInto { target, value } = &copy.kind else {
        panic!("expected CopyInto: {copy:?}")
    };
    assert_eq!(target.span, copy.span);
    assert_eq!(value.span, copy.span);
    let HirExpressionKind::FormatCall(template, args) = &value.kind else {
        panic!("caller formatting")
    };
    assert_eq!(interner.resolve(*template), "§ §\n");
    assert_eq!(args.len(), 2);
    assert!(copy.ty.is_none());
    let analyzed = crate::program::analyze_prepared_program_path(&session, &path, source).unwrap();
    let def = analyzed
        .resolver
        .deprecated_io_console(&analyzed.interner)
        .unwrap();
    assert!(
        analyzed
            .resolver
            .lookup(
                analyzed
                    .interner
                    .lookup(crate::semantic::deprecated_io::CONSOLE_NAMESPACE)
                    .unwrap()
            )
            .is_none()
    );
    assert!(
        !analyzed
            .hir
            .items
            .iter()
            .any(|item| matches!(item.kind, HirItemKind::Import(_)))
    );
    let stmts = &analyzed.hir.entry.as_ref().unwrap().statements;
    let HirStatementKind::Expr(sink) = &stmts[0].kind else {
        panic!("output statement")
    };
    let HirExpressionKind::SinkInto { sink: receiver, .. } = &sink.kind else {
        panic!("expected typed SinkInto: {sink:?}")
    };
    assert_eq!(sink.span, copy.span);
    assert!(receiver.ty.is_some());
    assert!(
        matches!(&receiver.kind, HirExpressionKind::Field(namespace, _) if matches!(namespace.kind, HirExpressionKind::Path(id) if id == def))
    );
    let HirStatementKind::Local(line) = &stmts[1].kind else {
        panic!("line initializer")
    };
    let HirExpressionKind::MethodCall(namespace, member, _, args, _) = &line.init.as_ref().unwrap().kind else {
        panic!("line call")
    };
    assert!(args.is_empty());
    assert!(
        analyzed.interner.resolve(*member) == "read_line"
            && matches!(namespace.kind, HirExpressionKind::Path(id) if id == def)
    );
    let HirStatementKind::Local(all) = &stmts[2].kind else {
        panic!("whole-input initializer")
    };
    assert!(matches!(all.init.as_ref().unwrap().kind, HirExpressionKind::ReadLine));
}

#[test]
fn deprecated_io_rewrite_source_emission_registers_hidden_members() {
    use crate::{Compiler, Output, Target};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("standalone.fab");
    std::fs::write(
        &path,
        r#"+++ toml
locale = "en"

+++ faber
main {
    let string __faber_compat_console_0 ← "local"
    let _ line ← read line
    print __faber_compat_console_0, line
    write "tail"
    warn 42, 73
}
"#,
    )
    .unwrap();
    for target in [Target::HirRust, Target::HirTypeScript, Target::HirGo] {
        if !target.is_available() {
            continue;
        }
        let result = Compiler::new(Config::default().with_dev_locale_root().with_target(target)).compile(&path);
        let output = result
            .output
            .unwrap_or_else(|| panic!("{target}: {:?}", result.diagnostics));
        let (code, patterns): (&str, &[&str]) = match &output {
            Output::Rust(output) => (
                &output.code,
                &[
                    "pub mod __faber_compat_console_1 {",
                    "pub(crate) fn read_line() -> Result<Option<String>, String>",
                    "sermo_open(\"consolum:lege\")",
                    "let l_line: Option<String> = faber::trap::fail_result(crate::__faber_compat_console_1::read_line());",
                    "pub static __faber_const_out: std::sync::LazyLock<ConsoleOut>",
                    "pub static __faber_const_err: std::sync::LazyLock<ConsoleErr>",
                    "impl crate::sink::Sink<String> for ConsoleOut",
                    "impl crate::sink::Sink<String> for ConsoleErr",
                    "pub trait Sink<T> {",
                    "pub enum IoFault {",
                    "sermo_open(\"consolum:dic\")",
                    "sermo_open(\"consolum:mone\")",
                    "faber::trap::exit_on_trap();",
                    "faber::trap::ok(faber::stdout::write_raw(",
                    "faber::trap::ok(faber::stdout::ewrite_raw(",
                    "faber::Trap::Other(\"sink failed\")",
                    "let l___faber_compat_console_0: String = \"local\".to_string();",
                ],
            ),
            Output::TypeScript(output) => {
                let (binding, _) = output
                    .code
                    .split_once("import { console as ")
                    .unwrap()
                    .1
                    .split_once(" } from \"@faber/runtime\";")
                    .unwrap();
                for expression in ["readLine()", "writePartial(arg)", "writeErr(arg)"] {
                    assert!(output.code.contains(&format!("{binding}.{expression}")), "{}", output.code);
                }
                (
                    &output.code,
                    &[
                        "namespace __faber_compat_console_1 {",
                        "export const read_line =",
                        "const l_line: string | null = __faber_compat_console_1.read_line();",
                        "export class ConsoleOut { sink(arg: string)",
                        "export class ConsoleErr { sink(arg: string)",
                        "export const out = new ConsoleOut();",
                        "export const err = new ConsoleErr();",
                        "__faber_compat_console_1.out.sink(",
                        "__faber_compat_console_1.err.sink(",
                        "if (!r.ok)",
                        "throw __faberRaise(t, __faberAbortClass(t), false);",
                        "process.exitCode = __c;",
                        "const l___faber_compat_console_0: string = \"local\";",
                    ],
                )
            }
            Output::Go(output) => (
                &output.code,
                &[
                    "\"faber/rt\"",
                    "\"fmt\"",
                    "\"os\"",
                    "l_line := rt.SermoReadLine()",
                    "defer rt.TrapHandle()",
                    "l___faber_compat_console_0 := \"local\"",
                    "if _, err := fmt.Print(",
                    "if _, err := fmt.Fprint(os.Stderr, ",
                    "); err != nil {\n        panic(rt.TrapFailUnhandled(err.Error()))",
                ],
            ),
            _ => panic!("unexpected source target {target}"),
        };
        for pattern in patterns {
            assert!(code.contains(pattern), "{target}: missing {pattern:?}\n{code}");
        }
    }
}
