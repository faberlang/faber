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
        #[cfg(feature = "hir-rust")]
        Some(Output::Rust(output)) => output.code,
        #[cfg(feature = "hir-go")]
        Some(Output::Go(output)) => output.code,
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

/// `list<int> ↦ list<int, size 2>` over capacity on Go: the runner's shared
/// bounded-list failure (`list to bounded list conversion failed`, class 65),
/// not a route-local `bounded collection conversion exceeds capacity` trap of
/// the program-logic class.
#[cfg(feature = "hir-go")]
#[test]
fn bounded_trap_text_go_list_over_capacity() {
    let source = "+++\nlocale = \"en\"\n+++ faber\nmain {\n    let list<int> raw ← [1, 2, 3]\n    let list<int, size 2> a ← raw ↦ list<int, size 2>\n    print a.length()\n}\n\n+++ text stdout\n";
    let code = emit(source, Target::HirGo);
    assert!(
        code.contains("panic(rt.TrapFailWith(rt.ExitConversion, \"list to bounded list conversion failed\"))"),
        "{code}"
    );
    assert!(!code.contains("bounded collection conversion exceeds capacity"), "{code}");
}

/// `string ↦ string[4]` and `ascii ↦ ascii[2]` over capacity on Swift: the
/// runner's shared bounded-text and bounded-ascii conversion failures
/// (class 65), not a route-local `… store: length … exceeds capacity …`
/// trap of the program-logic class.
#[cfg(feature = "hir-swift")]
#[test]
fn bounded_trap_text_swift_bounded_text_and_ascii() {
    for (source, expected) in [
        (
            "+++\nlocale = \"en\"\n+++ faber\nmain {\n    let string raw ← \"abcdef\"\n    let string[4] a ← raw ↦ string[4]\n    print a ↦ string\n}\n\n+++ text stdout\n",
            r#"faberFail("text to bounded text conversion failed", 65)"#,
        ),
        (
            "+++\nlocale = \"en\"\n+++ faber\nmain {\n    let ascii raw ← 'abc'\n    let ascii[2] a ← raw ↦ ascii[2]\n    print a ↦ string\n}\n\n+++ text stdout\n",
            r#"faberFail("ascii to bounded ascii conversion failed", 65)"#,
        ),
    ] {
        let code = emit(source, Target::HirSwift);
        assert!(code.contains(expected), "{code}");
        assert!(!code.contains("exceeds capacity"), "{code}");
    }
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

#[cfg(feature = "hir-ts")]
#[test]
fn bounded_trap_text_typescript_ascii_pack() {
    let code = emit(
        include_str!("../../../corpus/behavior/conversio-error-sites/ascii-pack-width-trap/main.fab"),
        Target::HirTypeScript,
    );
    for (guard, message) in [
        ("if (n < 0)", "ascii packing cannot use a negative source"),
        ("if (s.length > 2)", "ascii packing exceeds the available width"),
    ] {
        assert!(
            code.contains(&format!("{guard} {{ throw __faberRaise(\"{message}\",70,false);")),
            "{code}"
        );
    }
    let code = emit(
        include_str!("../../../corpus/behavior/conversio-error-sites/ascii-pack-recovery/main.fab"),
        Target::HirTypeScript,
    );
    for guard in ["if (n < 0)", "if (s.length > 2)"] {
        assert!(code.contains(&format!("{guard} {{ return l_fallback;")), "{code}");
    }
}

#[cfg(feature = "hir-swift")]
#[test]
fn bounded_trap_text_swift_bytes() {
    let code = emit(BYTES, Target::HirSwift);
    assert!(code.contains("list<b8> to bounded list<b8> conversion failed"), "{code}");
    let code = emit(LIST, Target::HirSwift);
    assert!(code.contains("list to bounded list conversion failed"), "{code}");
}

#[cfg(feature = "hir-swift")]
#[test]
fn bounded_trap_text_swift_text_index() {
    for fixture in [
        include_str!("../../../corpus/behavior/exit-status/a-text-index-past-the-end-exits-seventy/main.fab"),
        include_str!("../../../corpus/reference/type/textus/index-death-negative.fab"),
    ] {
        let code = emit(fixture, Target::HirSwift);
        assert!(
            code.contains(r#"faberFail("expected non-negative integer index", 70)"#),
            "{code}"
        );
        assert!(code.contains(r#"faberFail("text index out of bounds", 70)"#), "{code}");
    }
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

/// `list<int> ↦ list<i8, size 2>` converts each element and then gates the
/// capacity: the over-capacity failure is the same conversion as the native
/// carrier's count gate (`list<int> ↦ list<int, size 2>`, class 65) and
/// shares its recovery, so it raises the conversion class 65 with the same
/// words, as the CLIF, C, Rust and Python routes do; not the generic 70.
#[cfg(any(feature = "hir-ts", feature = "hir-swift"))]
#[test]
fn bounded_list_over_capacity_keeps_the_conversion_class() {
    let source = "+++\nlocale = \"en\"\n+++ faber\nmain {\n    let list<int> raw ← [1, 2, 3]\n    let list<i8, size 2> a ← raw ↦ list<i8, size 2>\n    print a.length()\n}\n\n+++ text stdout\n";
    // The capacity gate is the `__v.length > 2 ?` arm. A failing element is
    // the other arm of the same conversion: CLIF folds an element failure
    // and the capacity gate into one conversion-path trap, so TypeScript
    // must raise the conversion class 65 there too, with the same words.
    #[cfg(feature = "hir-ts")]
    {
        let code = emit(source, Target::HirTypeScript);
        assert!(
            code.contains(r#"catch { throw __faberRaise("list to bounded list conversion failed",65,false); } })("#),
            "{code}"
        );
        assert!(
            !code.contains(r#"catch { throw __faberRaise("list to bounded list conversion failed",70,false);"#),
            "{code}"
        );
    }
    #[cfg(feature = "hir-ts")]
    {
        let code = emit(source, Target::HirTypeScript);
        assert!(
            code.contains(
                r#"__v.length > 2 ? (() => { throw __faberRaise("list to bounded list conversion failed",65,false); })()"#
            ),
            "{code}"
        );
    }
    #[cfg(feature = "hir-swift")]
    {
        let code = emit(source, Target::HirSwift);
        assert!(
            code.contains(r#"faberFail("list to bounded list conversion failed", 65)"#),
            "{code}"
        );
        assert!(
            !code.contains(r#"faberFail("list to bounded list conversion failed", 70)"#),
            "{code}"
        );
    }
}

/// `list<int> ↦ list<i8>` without a capacity: a failing element is still the
/// list conversion failing (CLIF and the interpreter: `value to list
/// conversion failed` through the conversion trap path), so every standalone
/// route copies the shared words and keeps class 65, not the generic 70 or a
/// route-local `list numeric conversion failed`. With a capacity, CLIF folds
/// a failing element into the bounded-list words.
#[cfg(feature = "hir-ts")]
#[test]
fn list_element_failure_keeps_the_conversion_class() {
    let source = "+++\nlocale = \"en\"\n+++ faber\nmain {\n    let list<int> raw ← [1, 300]\n    let list<i8> a ← raw ↦ list<i8>\n    print a.length()\n}\n\n+++ text stdout\n";
    let bounded = "+++\nlocale = \"en\"\n+++ faber\nmain {\n    let list<int> raw ← [1, 300]\n    let list<i8, [2]> a ← raw ↦ list<i8, [2]>\n    print a.length()\n}\n\n+++ text stdout\n";
    let code = emit(source, Target::HirTypeScript);
    assert!(
        code.contains(r#"catch { throw __faberRaise("value to list conversion failed",65,false); } })("#),
        "{code}"
    );
    assert!(
        !code.contains(r#"catch { throw __faberRaise("value to list conversion failed",70,false);"#),
        "{code}"
    );
    #[cfg(feature = "hir-swift")]
    {
        let code = emit(source, Target::HirSwift);
        assert_eq!(
            code.matches(r#"faberFail("value to list conversion failed", 65)"#)
                .count(),
            1,
            "{code}"
        );
        assert!(!code.contains("list numeric conversion failed"), "{code}");
        // With a capacity the element guard and the capacity gate share the
        // bounded-list words.
        let code = emit(bounded, Target::HirSwift);
        assert_eq!(
            code.matches(r#"faberFail("list to bounded list conversion failed", 65)"#)
                .count(),
            2,
            "{code}"
        );
        assert!(!code.contains("list numeric conversion failed"), "{code}");
    }
    #[cfg(feature = "hir-rust")]
    {
        // The Rust runtime trap wrap renders the shared identity as
        // `Trap::Conversion("value", "list")`.
        let code = emit(source, Target::HirRust);
        assert!(code.contains("Trap::Conversion(\"value\", \"list\")"), "{code}");
        assert!(!code.contains("list numeric conversion failed"), "{code}");
        let code = emit(bounded, Target::HirRust);
        assert!(code.contains("Trap::Conversion(\"list\", \"bounded list\")"), "{code}");
        assert!(!code.contains("list numeric conversion failed"), "{code}");
    }
}
