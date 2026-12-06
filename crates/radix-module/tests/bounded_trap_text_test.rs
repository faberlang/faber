//! The real conversion pipeline keeps bounded-buffer trap text in sync.
use radix_module::{Output, Target, program::compile_cli_source};

const TEXT: &str =
    include_str!("../../../corpus/behavior/bounded-textus/store-over-the-bound-traps-with-the-carrier-text/main.fab");
const BYTES: &str =
    include_str!("../../../corpus/behavior/bounded-octeti/store-over-the-bound-traps-with-the-carrier-text/main.fab");
const ASCII: &str =
    include_str!("../../../corpus/behavior/bounded-string-conversio/ascii-shrink-conversion-trap/main.fab");
#[cfg(any(feature = "mir-sexp", feature = "hir-swift"))]
const LIST: &str = include_str!("../../../corpus/behavior/bounded-lista/list-conversion-trap/main.fab");
const RECOVERY: &str = include_str!(
    "../../../corpus/behavior/bounded-octeti/bounded-octeti-recovery-supplies-the-fallback-on-overflow/main.fab"
);

fn emit(fixture: &str, target: Target) -> String {
    let source = fixture
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\n+++ text stdout")
        .unwrap()
        .0;
    let result = compile_cli_source("bounded-trap.fab", source, target);
    match result.output {
        Some(Output::TypeScript(output)) => output.code,
        Some(Output::Python(output)) => output.code,
        #[cfg(feature = "hir-swift")]
        Some(Output::Swift(output)) => output.code,
        #[cfg(feature = "mir-sexp")]
        Some(Output::Sexp(output)) => output.code,
        _ => panic!("{target:?}: {:?}", result.diagnostics),
    }
}

fn check(target: Target) {
    for (fixture, expected) in [
        (TEXT, "text to bounded text conversion failed"),
        (BYTES, "list<b8> to bounded list<b8> conversion failed"),
    ] {
        let code = emit(fixture, target);
        assert!(code.contains(expected), "{target:?}: {code}");
        assert!(!code.contains("conversion to a bounded buffer failed"), "{target:?}: {code}");
    }
    let code = emit(RECOVERY, target);
    let recovery = match target {
        Target::HirPython => "2, lambda:",
        Target::HirTypeScript => "if (v.length > 2) { return",
        #[cfg(feature = "mir-sexp")]
        Target::MirSexp => "(if (<= (length v) 2) v t2)",
        _ => unreachable!(),
    };
    assert!(code.contains(recovery), "{target:?}: {code}");
}

#[cfg(feature = "hir-ts")]
#[test]
fn bounded_trap_text_typescript() {
    check(Target::HirTypeScript);
}
#[cfg(feature = "hir-python")]
#[test]
fn bounded_trap_text_python() {
    check(Target::HirPython);
}
#[cfg(feature = "mir-sexp")]
#[test]
fn bounded_trap_text_sexp() {
    check(Target::MirSexp);
}

#[cfg(feature = "mir-sexp")]
#[test]
fn bounded_trap_text_sexp_list_and_ascii() {
    for (fixture, expected) in [
        (LIST, "list to bounded list conversion failed"),
        (ASCII, "ascii to bounded ascii conversion failed"),
    ] {
        let code = emit(fixture, Target::MirSexp);
        assert!(code.contains(expected), "{code}");
    }
}

#[cfg(feature = "hir-ts")]
#[test]
fn bounded_trap_text_typescript_ascii() {
    let code = emit(ASCII, Target::HirTypeScript);
    assert!(code.contains("ascii to bounded ascii conversion failed"), "{code}");
}

#[cfg(feature = "hir-swift")]
#[test]
fn bounded_trap_text_swift_bytes() {
    let code = emit(BYTES, Target::HirSwift);
    assert!(code.contains("list<b8> to bounded list<b8> conversion failed"), "{code}");
    let code = emit(LIST, Target::HirSwift);
    assert!(code.contains("list to bounded list conversion failed"), "{code}");
}

#[cfg(feature = "mir-clif")]
#[test]
fn bounded_trap_text_clif_ascii_and_text() {
    for (fixture, message) in [
        (ASCII, "ascii to bounded ascii conversion failed"),
        (TEXT, "text to bounded text conversion failed"),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        let result = compile_cli_source("bounded-trap.fab", source, Target::MirClif);
        let Some(Output::ClifObject(output)) = result.output else {
            panic!("{:?}", result.diagnostics)
        };
        assert!(
            output
                .bytes
                .windows(message.len())
                .any(|bytes| bytes == message.as_bytes()),
            "CLIF object missing {message}"
        );
    }
}
