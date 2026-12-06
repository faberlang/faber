//! Target emission of existing bounded borrow exemplars: a view binds or
//! returns the existing carrier, rather than rebuilding the collection.
#![cfg(any(
    feature = "mir-wasm",
    feature = "mir-sexp",
    feature = "hir-ts",
    feature = "hir-go",
    feature = "hir-python"
))]

use radix_module::{Output, Target, program::compile_cli_source};

const DIRECT: &str = include_str!("../../../corpus/reference/concept/ref-bounded-view/ref-bounded-view.fab");
const RETURNED: &str = include_str!("../../../corpus/behavior/ref-bounded-view-return-en/main.fab");

fn emit(fixture: &str, target: Target) -> String {
    let (_, rest) = fixture.split_once("+++ faber\n").unwrap();
    let (source, _) = rest.split_once("\n+++ text stdout\n").unwrap();
    let result = compile_cli_source("bounded-view.fab", source, target);
    match result.output {
        Some(Output::TypeScript(output)) => output.code,
        Some(Output::Go(output)) => output.code,
        Some(Output::Python(output)) => output.code,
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
