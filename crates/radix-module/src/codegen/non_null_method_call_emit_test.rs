//! audit1-a2 emission pins: `value!.method(..)` is a method call on the
//! asserted payload. Before the HIR normalisation the Rust emit was
//! `s.length.clone()()` (a field call), TS kept the Faber method name, and Go
//! emitted `s.Length()` on a `*string`; every backend now sees an ordinary
//! `MethodCall` whose receiver is `NonNull(value, Value)`.
//!
//! Targets that cannot express the assertion reject it by name.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};

const SOURCE: &str = r"
functio involve(lista<numerus> v) → lista<numerus> ∪ nihil { redde v }
functio salve() → textus ∪ nihil { redde 'salve' }

incipit {
    sit lista<numerus> base ← [1, 2]
    varia lista<numerus> ∪ nihil xs ← involve(base)
    xs!.appende(3)
    nota xs!.longitudo()
    nota xs![0]
    sit textus ∪ nihil t ← salve()
    nota t!.longitudo()
}
";

fn compile(target: Target) -> crate::CompileResult {
    let session = Session::new(Config::default().with_target(target).with_latin_locale());
    crate::driver::compile(&session, "non-null-call.fab", SOURCE, ModuleCompileRequest::default())
}

fn emit(target: Target) -> String {
    let result = compile(target);
    assert!(result.success(), "{target} compilation failed: {:?}", result.diagnostics);
    match result.output.expect("output") {
        crate::Output::Rust(out) => out.code,
        crate::Output::Go(out) => out.code,
        crate::Output::TypeScript(out) => out.code,
        crate::Output::Faber(out) => out.code,
        crate::Output::Swift(out) => out.code,
        _ => panic!("unexpected output for {target}"),
    }
}

fn main_body(code: &str, marker: &str) -> String {
    code.split(marker).nth(1).expect("main marker").to_owned()
}

#[test]
fn rust_emits_method_calls_on_the_asserted_payload() {
    let code = emit(Target::HirRust);
    let main = main_body(&code, "fn main()");
    assert!(main.contains("let mut l_xs: Option<Vec<i64>>"), "{main}");
    // A mutating receiver borrows the stored value; a read borrows shared.
    assert!(
        main.contains(r"faber::trap::some((l_xs).as_mut(), faber::Trap::Nonnull).push(3);"),
        "{main}"
    );
    assert!(
        main.contains(r"faber::trap::some((l_xs).as_ref(), faber::Trap::Nonnull).len() as i64"),
        "{main}"
    );
    assert!(
        main.contains(r"faber::trap::some((l_t).as_ref(), faber::Trap::Nonnull).chars().count() as i64"),
        "{main}"
    );
    assert!(!main.contains("length.clone()()"), "{main}");
}

#[test]
fn ts_emits_method_calls_on_the_asserted_payload() {
    let code = emit(Target::HirTypeScript);
    // The assertion raises the runner's `unwrap of none` abort (worded by the
    // entry handler) and then the method runs on the narrowed payload.
    let unwrap = |name: &str, ty: &str| {
        format!(
            r#"(({name}) ?? (() => {{ throw __faberRaise("unwrap of none", __faberAbortClass("unwrap of none"), true); }})()) as {ty})"#
        )
    };
    let xs = unwrap("l_xs", "Array<number | bigint>");
    let t = unwrap("l_t", "string");
    assert!(code.contains(&format!("({xs}.push(3);")), "{code}");
    // A list length stays `.length`; a text length counts Unicode characters
    // on every target, so the asserted text payload is walked by code point.
    assert!(code.contains(&format!("({xs}.length")), "{code}");
    assert!(code.contains(&format!("Array.from(({t}).length")), "{code}");
    assert!(!code.contains("l_xs!"), "{code}");
    assert!(!code.contains("l_t!"), "{code}");
    assert!(!code.contains(".length()"), "{code}");
}

#[test]
fn go_emits_method_calls_through_the_pointer_storage() {
    let code = emit(Target::HirGo);
    // A mutating receiver writes through the pointer storage.
    assert!(code.contains("(*l_xs) = append((*l_xs), 3)"), "{code}");
    // A read asserts the pointer first, aborting with the runner's
    // `unwrap of none` line, then dereferences the checked pointer.
    let unwrap = |name: &str, ty: &str| {
        format!(
            r#"(*func() *{ty} {{ p := {name}; if p == nil {{ panic(rt.TrapFail("unwrap of none")) }}; return p }}())"#
        )
    };
    let xs = unwrap("l_xs", "[]int");
    let t = unwrap("l_t", "string");
    assert!(code.contains(&format!("len({xs})")), "{code}");
    assert!(code.contains(&format!("len([]rune({t}))")), "{code}");
    // Indexing an optional list dereferences the checked pointer too.
    assert!(code.contains(&format!("{xs}[0]")), "{code}");
    assert!(!code.contains(".Length()"), "{code}");
}

#[test]
fn swift_emits_the_assertion_through_the_unwrap_property() {
    // The asserted payload aborts with the runner's `unwrap of none` line
    // (the trap contract) through the `faberUnwrapped` property, whose
    // `_modify` accessor keeps a mutating receiver mutating in place
    // (`xs!.append(3)`); a helper function would return an immutable copy
    // and not compile. The index form keeps Swift's `!` place.
    let code = emit(Target::HirSwift);
    assert!(code.contains("l_xs.faberUnwrapped.append(3)"), "{code}");
    assert!(code.contains("l_xs.faberUnwrapped.count"), "{code}");
    assert!(code.contains("l_xs![faberChecked: 0]"), "{code}");
    assert!(
        code.contains(
            "subscript(faberChecked index: Int) -> Element {\n        get {\n            guard index >= 0 && index < count else { faberFail(\"array index out of bounds\", 70) }\n            return self[index]\n        }\n        _modify {\n            guard index >= 0 && index < count else { faberFail(\"array index out of bounds\", 70) }"
        ),
        "{code}"
    );
    assert!(code.contains("l_t.faberUnwrapped.unicodeScalars.count"), "{code}");
    assert!(code.contains("var faberUnwrapped: Wrapped"), "{code}");
    assert!(code.contains("_modify"), "{code}");
    assert!(code.contains("faberAbort(\"unwrap of none\")"), "{code}");
}

#[test]
fn faber_round_trips_the_non_null_method_spelling() {
    let code = emit(Target::HirFaber);
    assert!(code.contains("xs!.appende(3)"), "{code}");
    assert!(code.contains("xs!.longitudo()"), "{code}");
    assert!(code.contains("t!.longitudo()"), "{code}");
}

#[test]
fn go_rejects_a_non_null_receiver_it_cannot_write_through() {
    // `inverte` has only a binding-place statement form in Go; a `!` receiver
    // is rejected by name instead of emitting a non-compiling method call.
    let source = r"
functio involve(lista<numerus> v) → lista<numerus> ∪ nihil { redde v }
incipit {
    varia lista<numerus> ∪ nihil xs ← involve([1, 2])
    nota xs!.inverte()
}
";
    let session = Session::new(
        Config::default()
            .with_target(Target::HirGo)
            .with_latin_locale(),
    );
    let result = crate::driver::compile(&session, "non-null-go-reject.fab", source, ModuleCompileRequest::default());
    assert!(!result.success());
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| format!("{d:?}").contains("go_non_null_mutating_receiver_unsupported_not_yet")),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn unsupported_targets_reject_the_assertion_by_name() {
    // The Python leaf lowers the assertion (a `_faber_nonnull` guard), so only
    // the targets with no lowering remain here.
    for (target, issue) in [(Target::HirHaskell, "haskell_target_unsupported_not_yet")] {
        let result = compile(target);
        assert!(!result.success(), "{target} must not accept `!.`");
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| format!("{d:?}").contains(issue)),
            "{target}: {:?}",
            result.diagnostics
        );
    }
}
