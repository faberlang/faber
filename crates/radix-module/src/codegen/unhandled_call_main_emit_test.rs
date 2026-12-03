//! D17.8 (fi6c) emission pins: an unhandled failable call directly in `main`
//! is a panic on every HIR backend that runs programs; the same call inside a
//! handler still propagates or recovers, and a failable call in a helper is
//! still refused by name (`E1137` `FailableCallRequiresHandler`).

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, ModuleCompileRequest, Session};

const DECLS: &str = r#"
functio risky(numerus n) → numerus ⇥ textus {
    si n ≺ 0 { iace "negative input" }
    redde n + 1
}

functio check(numerus n) → vacuum ⇥ textus {
    si n ≺ 0 { iace "check failed" }
}

genus Konto {
    varia numerus saldo

    functio nimm(numerus n) → numerus ⇥ textus {
        si n ≻ ego.saldo { iace "insufficient funds" }
        redde ego.saldo - n
    }
}
"#;

const MAIN: &str = r"
incipit {
    check(1)
    sit numerus x ← risky(2)
    nota x + risky(3)
    sit Konto k ← Konto { saldo = 5 }
    nota k.nimm(1)
}
";

const HANDLED: &str = r"
incipit {
    fac {
        sit numerus x ← risky(-1)
        nota x
    } cape err {
        nota err
    }
}
";

fn compile(target: Target, source: &str) -> crate::CompileResult {
    let session = Session::new(Config::default().with_latin_locale().with_target(target));
    crate::driver::compile(&session, "unhandled.fab", source, ModuleCompileRequest::default())
}

fn emit(target: Target, source: &str) -> String {
    let result = compile(target, source);
    assert!(result.success(), "{target} compilation failed: {:?}", result.diagnostics);
    match result.output.expect("output") {
        crate::Output::Rust(out) => out.code,
        crate::Output::Go(out) => out.code,
        crate::Output::TypeScript(out) => out.code,
        crate::Output::Swift(out) => out.code,
        crate::Output::Python(out) => out.code,
        _ => panic!("unexpected output for {target}"),
    }
}

fn main_body(code: &str, marker: &str) -> String {
    code.split(marker).nth(1).expect("main marker").to_owned()
}

#[test]
fn rust_aborts_on_an_unhandled_failable_call_in_main() {
    let code = emit(Target::HirRust, &format!("{DECLS}{MAIN}"));
    let main = main_body(&code, "fn main()");
    // An unhandled failable call preserves the payload and its selected exit class.
    assert!(main.contains("faber::trap::fail_result(check(1))"), "{main}");
    assert!(main.contains("faber::trap::fail_result(risky(2))"), "{main}");
    assert!(main.contains("faber::trap::fail_result(l_k.nimm(1))"), "{main}");
}

#[test]
fn ts_throws_on_an_unhandled_failable_call_in_main() {
    let code = emit(Target::HirTypeScript, &format!("{DECLS}{MAIN}"));
    let main = main_body(&code, "(() => {\n");
    // The unwrap raises the runner's trap with the abort class of its error
    // text, which the entry handler words as the runner's `error:` line.
    let unwrap = "if (!r.ok) { const t = typeof r.error === \"string\" ? r.error";
    assert_eq!(main.matches(unwrap).count(), 4, "check, two risky, one method:\n{main}");
    assert_eq!(
        main.matches("throw __faberRaise(t, __faberAbortClass(t), false)")
            .count(),
        4,
        "check, two risky, one method:\n{main}"
    );
    assert!(main.contains("})(check(1))"), "{main}");
    assert!(main.contains("})(risky(2))"), "{main}");
    assert!(main.contains("})(l_k.nimm(1))"), "{main}");
}

#[test]
fn go_panics_on_an_unhandled_failable_call_in_main() {
    let code = emit(Target::HirGo, &format!("{DECLS}{MAIN}"));
    let main = main_body(&code, "func main()");
    assert!(
        main.contains("func() { err := check(1); if err != nil { panic(rt.TrapFailUnhandled(err.Error())) } }()"),
        "{main}"
    );
    assert!(
        main.contains(
            "l_x := func() int { v, err := risky(2); if err != nil { panic(rt.TrapFailUnhandled(err.Error())) }; return v }()"
        ),
        "{main}"
    );
    assert!(
        main.contains(
            "func() int { v, err := l_k.Nimm(1); if err != nil { panic(rt.TrapFailUnhandled(err.Error())) }; return v }()"
        ),
        "{main}"
    );
}

#[test]
fn swift_aborts_on_an_unhandled_failable_call_in_main() {
    let code = emit(Target::HirSwift, &format!("{DECLS}{MAIN}"));
    let main = main_body(&code, "struct Main");
    assert!(main.contains("faberTryBang { try check(n: 1) }"), "{main}");
    assert!(main.contains("faberTryBang { try risky(n: 2) }"), "{main}");
    assert!(main.contains("faberTryBang { try l_k.nimm(n: 1) }"), "{main}");
    assert!(!main.contains("try!"), "{main}");
}

#[test]
fn python_raises_the_error_from_an_unhandled_failable_call_in_main() {
    let source = format!("{DECLS}{MAIN}").replace("numerus", "i32");
    let code = emit(Target::HirPython, &source);
    let main = main_body(&code, "def _faber_main():");
    let guard = main_body(&code, "if __name__ == \"__main__\":");
    assert!(guard.contains("    try:\n        _faber_main()"), "{guard}");
    assert!(main.contains("check(1)"), "{main}");
    assert!(main.contains("x = risky(2)"), "{main}");
    assert!(code.contains("raise FaberError(\"negative input\")"), "{code}");
}

#[test]
fn a_handled_call_in_main_keeps_its_handler_on_every_backend() {
    let source = format!("{DECLS}{HANDLED}");
    let ts = emit(Target::HirTypeScript, &source);
    assert!(!ts.contains("throw __faberRaise(t, __faberAbortClass(t)"), "{ts}");
    assert!(ts.contains("const t"), "{ts}");
    let go = emit(Target::HirGo, &source);
    assert!(!go.contains("panic(rt.TrapFailUnhandled(err.Error()))"), "{go}");
    assert!(go.contains("x, err := risky(int(-1))"), "{go}");
    let swift = emit(Target::HirSwift, &source);
    assert!(!swift.contains("try!"), "{swift}");
    assert!(!swift.contains("fatalError(\"\\(e)\")"), "{swift}");
    assert!(swift.contains("} catch {"), "{swift}");
}

#[test]
fn a_failable_call_in_a_helper_is_still_rejected() {
    let helper = "
functio helper() → numerus {
    redde risky(1)
}
incipit { nota helper() }
";
    for target in [Target::HirRust, Target::HirTypeScript, Target::HirGo, Target::HirSwift] {
        let result = compile(target, &format!("{DECLS}{helper}"));
        assert!(!result.success(), "{target} must reject a failable call in a helper");
        assert!(
            result.diagnostics.iter().any(|diagnostic| {
                diagnostic.code == Some("E1137")
                    && diagnostic.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)
            }),
            "{target}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn swift_aborts_through_faber_try_bang_for_a_throwing_callee_in_main() {
    let source = r#"
discretio GuardError {
    Invalid { textus causa }
}

functio guarded(numerus value) → numerus ⇥ GuardError {
    si value ≺ 0 { iace finge Invalid { causa = "negative" } }
    redde value
}

incipit {
    nota guarded(2)
}
"#;
    let code = emit(Target::HirSwift, source);
    assert!(code.contains("faberTryBang { try guarded(value: 2) }"), "{code}");
    // The thrown error's message reaches the runner's fail line, which exits
    // with the unhandled-abort status 70.
    assert!(code.contains("faberFail(FaberRuntimeError.message(from: error), 70)"), "{code}");
    assert!(!code.contains("try!"), "{code}");
}
