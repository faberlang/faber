#![cfg(feature = "private-tests")]
//! A C borrowed result must not take the static by-value return path.

use crate::test_support::{inline, program, run_c_code};

#[test]
fn bounded_ref_return_does_not_copy_parameters_or_receiver_fields() {
    for (fixture, direct_return, direct_call) in [
        (
            include_str!("../../../corpus/behavior/ref-bounded-view-return-en/main.fab"),
            "return ((p_flag) ? p_a : p_b);",
            "l_first = f_choose(l_a, l_b, (1));",
        ),
        (
            include_str!("../../../corpus/behavior/ref-bounded-view-receiver-en/main.fab"),
            "return (faber_self)->m_values;",
            "l_first = g_Holder_choose(l_holder, l_other, (1));",
        ),
    ] {
        let (_, rest) = fixture.split_once("+++ faber\n").unwrap();
        let (source, expected) = rest.split_once("\n+++ text stdout\n").unwrap();
        let code = program("bounded-ref-return.fab", &inline(source));
        assert!(!code.contains("faber_list_i64_copy_into_fixed("), "{code}");
        assert!(code.contains(direct_return), "{code}");
        assert!(code.contains(direct_call), "{code}");
        assert_eq!(run_c_code(&code), expected);
    }
}

#[test]
fn bounded_ref_return_through_static_closure_needs_no_result_arena() {
    let source = r#"
fn inspect(ref list<int, size 4> origin, ref list<int, size 4> alternate) static → int {
    let _ choose ← (ref list<int, size 4> a, ref list<int, size 4> b) static → ref list<int, size 4> ∴ do {
        let list<int, size 4> scratch ← [7]
        if scratch[0] ≡ 7 { return a }

        return b
    }
    ref list<int, size 4> view ← choose(origin, alternate)
    return view[0]
}
main {
    mut list<int, size 4> source ← [1]
    let list<int, size 4> alternate ← [9]
    print inspect(source, alternate)
    source[0] ← 2
    print source[0]
}
"#;
    let code = program("bounded-ref-indirect-return.fab", &inline(source));
    assert!(code.contains("return p_a;"), "{code}");
    assert!(code.contains("return p_b;"), "{code}");
    assert!(!code.contains("faber_sret_list_i64_4"), "{code}");
    assert!(!code.contains("faber_stack_arena_init("), "{code}");
    assert!(
        code.contains("faber_list_i64_init_fixed("),
        "scratch stays on stack: {code}"
    );
    assert_eq!(run_c_code(&code), "1\n2\n");
}

#[test]
fn bounded_ref_return_does_not_expose_a_temporary_from_static_closure() {
    let source = r#"
main {
    let _ select ← (ref list<int, size 4> arg, bool flag) static → ref list<int, size 4> ∴ do {
        ref list<int, size 4> selected ← flag ✓ arg ✗ [2]
        return selected
    }
    let list<int, size 4> source ← [1]
    ref list<int, size 4> view ← select(source, false)
    print view[0]
}
"#;
    let result =
        crate::test_support::compile_c("bounded-ref-temporary-return.fab", &inline(source));
    if let Some(radix_module::Output::C(output)) = result.output {
        panic!("a temporary borrow escaped:\n{}", output.code);
    }
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.code == Some("E1539")),
        "{:?}",
        result.diagnostics
    );
}
