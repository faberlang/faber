//! Target emission of existing bounded borrow exemplars: a view binds or
//! returns the existing carrier, rather than rebuilding the collection.
#![cfg(any(
    feature = "mir-wasm",
    feature = "mir-sexp",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-python",
    feature = "hir-swift",
    feature = "hir-c"
))]

use radix_module::{Output, Target, program::compile_cli_source};

const DIRECT: &str = include_str!("../../../corpus/reference/concept/ref-bounded-view/ref-bounded-view.fab");
const RETURNED: &str = include_str!("../../../corpus/behavior/ref-bounded-view-return-en/main.fab");

fn emit(fixture: &str, target: Target) -> String {
    let (_, rest) = fixture.split_once("+++ faber\n").unwrap();
    let (source, _) = rest.split_once("\n+++ text stdout\n").unwrap();
    emit_source(source, target)
}

fn emit_source(source: &str, target: Target) -> String {
    let result = compile_cli_source("bounded-view.fab", source, target);
    match result.output {
        Some(Output::TypeScript(output)) => output.code,
        Some(Output::Go(output)) => output.code,
        Some(Output::Python(output)) => output.code,
        #[cfg(feature = "hir-swift")]
        Some(Output::Swift(output)) => output.code,
        #[cfg(feature = "hir-c")]
        Some(Output::C(output)) => output.code,
        #[cfg(feature = "mir-wasm")]
        Some(Output::WasmText(output)) => output.code,
        #[cfg(feature = "mir-sexp")]
        Some(Output::Sexp(output)) => output.code,
        _ => panic!("{target:?}: {:?}", result.diagnostics),
    }
}

fn assert_emits(fixture: &str, target: Target, expected: &[&str]) {
    let code = emit(fixture, target);
    for fragment in expected {
        assert!(code.contains(fragment), "{target:?} missing {fragment:?}:\n{code}");
    }
}

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_shares_bounded_array_carriers() {
    let target = Target::HirTypeScript;
    assert_emits(DIRECT, target, &["let l_b: Array<number | bigint> = l_a;"]);
    assert_emits(
        RETURNED,
        target,
        &[
            "return (p_flag ? p_a : p_b);",
            "let l_first: Array<number | bigint> = choose(l_a, l_b, true);",
            "let l_second: Array<number | bigint> = choose(l_a, l_b, false);",
        ],
    );
}

#[cfg(feature = "hir-go")]
#[test]
fn go_shares_bounded_slice_backing_arrays() {
    let target = Target::HirGo;
    assert_emits(DIRECT, target, &["l_b := l_a\n"]);
    assert_emits(
        RETURNED,
        target,
        &[
            "return p_a\n",
            "return p_b\n",
            "l_first := choose(l_a, l_b, true)\n",
            "l_second := choose(l_a, l_b, false)\n",
        ],
    );
}

#[cfg(feature = "hir-python")]
#[test]
fn python_shares_bounded_list_objects() {
    let target = Target::HirPython;
    assert_emits(DIRECT, target, &["l_b = l_a\n"]);
    assert_emits(
        RETURNED,
        target,
        &[
            "return (p_a if p_flag else p_b)\n",
            "l_first = choose(l_a, l_b, True)\n",
            "l_second = choose(l_a, l_b, False)\n",
        ],
    );
}

#[cfg(feature = "mir-wasm")]
#[test]
fn wasm_shares_bounded_array_handles() {
    let target = Target::MirWasm;
    assert_emits(DIRECT, target, &["(local.set $l1 (local.get $l0))"]);
    assert_emits(
        RETURNED,
        target,
        &[
            "(local.set $t0 (local.get $l0))",
            "(local.set $t0 (local.get $l1))",
            "(return (local.get $t0))",
            "(local.set $t2 (call $choose (local.get $l0) (local.get $l1) (i32.const 1)))",
            "(local.set $l2 (local.get $t2))",
        ],
    );
}

#[cfg(feature = "mir-sexp")]
#[test]
fn sexp_shares_bounded_list_values() {
    let target = Target::MirSexp;
    assert_emits(DIRECT, target, &["(set! l1 l0)"]);
    assert_emits(
        RETURNED,
        target,
        &[
            "(set! t0 l0)",
            "(set! t0 l1)",
            "(faber-return t0)",
            "(set! t2 (u_choose l0 l1 #t))",
            "(set! l2 t2)",
        ],
    );
}

#[cfg(feature = "mir-sexp")]
#[test]
fn sexp_bounded_result_does_not_alias_its_two_sources_to_each_other() {
    let fixture = include_str!("../../../corpus/behavior/ref-bounded-view-receiver-en/main.fab");
    assert_emits(fixture, Target::MirSexp, &["(set! l2 t3)", "(set! l3 t4)"]);
}

// An admitted row must forward the named source through the bind, parameter
// and result. Targets that do not lower a carrier are not storage evidence.
#[test]
fn bounded_ref_carrier_variants_forward_the_original_storage() {
    let targets = [
        #[cfg(feature = "hir-ts")]
        Target::HirTypeScript,
        #[cfg(feature = "hir-go")]
        Target::HirGo,
        #[cfg(feature = "hir-python")]
        Target::HirPython,
        #[cfg(feature = "hir-swift")]
        Target::HirSwift,
        #[cfg(feature = "hir-c")]
        Target::HirC,
        #[cfg(feature = "mir-wasm")]
        Target::MirWasm,
        #[cfg(feature = "mir-sexp")]
        Target::MirSexp,
    ];
    for (ty, init, ts_ty, swift_ty, c_ty) in [
        (
            "list<int, size 0 ‥ 4>",
            "[1, 2]",
            "Array<number | bigint>",
            Some("[Int]"),
            Some("faber_list_i64 *"),
        ),
        (
            "list<b8, size 4>",
            "|01 02| ↦ list<b8, size 4>",
            "Array<number>",
            Some("[UInt8]"),
            Some("faber_list_b8 *"),
        ),
        (
            "string[8]",
            "\"hello\"",
            "string",
            Some("FaberBoundedString"),
            Some("const char *"),
        ),
        ("ascii[8]", "'hello'", "string", Some("[UInt8]"), Some("const char *")),
        ("queue<int, size 4>", "empty", "Array<number | bigint>", Some("[Int]"), None),
        ("stack<int, size 4>", "empty", "Array<number | bigint>", Some("[Int]"), None),
    ] {
        let source = format!(
            "fn borrow(ref {ty} a) → ref {ty} {{ return a }}\nmain {{\n let {ty} a ← {init}\n ref {ty} b ← a\n ref {ty} c ← borrow(b)\n print c.length()\n}}"
        );
        let temp = if ty.starts_with("list<b8") { "t2" } else { "t1" };
        let queue_or_stack = ty.starts_with("queue<") || ty.starts_with("stack<");
        for target in targets {
            let expected = match target {
                Target::HirTypeScript => [
                    "return p_a;".to_owned(),
                    format!("let l_b: {ts_ty} = l_a;"),
                    format!("let l_c: {ts_ty} = borrow(l_b);"),
                ]
                .to_vec(),
                Target::HirGo => ["return p_a", "l_b := l_a", "l_c := borrow(l_b)"]
                    .map(str::to_owned)
                    .to_vec(),
                Target::HirPython if !queue_or_stack => ["return p_a", "l_b = l_a", "l_c = borrow(l_b)"]
                    .map(str::to_owned)
                    .to_vec(),
                Target::HirSwift => {
                    let Some(ty) = swift_ty else { continue };
                    let result = if ty == "FaberBoundedString" {
                        "FaberBoundedString.store(borrow(a: l_b))"
                    } else {
                        "borrow(a: l_b)"
                    };
                    vec![
                        "return p_a".to_owned(),
                        format!("var l_b: {ty} = l_a"),
                        format!("var l_c: {ty} = {result}"),
                    ]
                }
                Target::HirC => {
                    let Some(ty) = c_ty else { continue };
                    vec![
                        "return p_a;".to_owned(),
                        format!("{ty}l_b = l_a;"),
                        format!("{ty}l_c = f_borrow(l_b);"),
                    ]
                }
                Target::MirWasm if !queue_or_stack => vec![
                    "(return (local.get $l0))".to_owned(),
                    "(local.set $l1 (local.get $l0))".to_owned(),
                    format!("(local.set ${temp} (call $borrow (local.get $l1)))"),
                    format!("(local.set $l2 (local.get ${temp}))"),
                ],
                Target::MirSexp => vec![
                    "(faber-return l0)".to_owned(),
                    "(set! l1 l0)".to_owned(),
                    format!("(set! {temp} (u_borrow l1))"),
                    format!("(set! l2 {temp})"),
                ],
                _ => continue,
            };
            let code = emit_source(&source, target);
            for line in expected {
                assert!(
                    code.lines().any(|actual| actual.trim() == line),
                    "{target:?} {ty}: missing {line}:\n{code}"
                );
            }
        }
    }
}
