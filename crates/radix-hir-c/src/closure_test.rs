//! Closures: a synthesized top-level function per closure, whose value is a `faber_fn`
//! (code plus environment). A closure over immutable enclosing bindings copies them into an
//! environment; one over a mutable binding is refused by name.

use crate::test_support::{emitted, rejected};

#[test]
fn a_non_capturing_closure_is_a_top_level_function() {
    let code = emitted("main {\n    let (int) → int dupla ← int x ∴ x * 2\n    print dupla(5)\n}");
    assert!(code.contains("static int64_t f_closure_0("), "{code}");
    assert!(code.contains("const faber_fn l_dupla"), "{code}");
    // Nothing is captured, so no environment is built.
    assert!(!code.contains("f_closure_0_env"), "{code}");
}

#[test]
fn a_block_closure_body_returns_from_its_function() {
    let code = emitted(
        "main {\n    let (int) → int f ← int x → int ∴ do {\n        let int y ← x + 1\n        return y * 2\n    }\n    print f(5)\n}",
    );
    assert!(code.contains("static int64_t f_closure_0("), "{code}");
    assert!(code.contains("const int64_t l_y ="), "{code}");
}

#[test]
fn a_closure_with_a_mut_list_parameter_takes_the_arena() {
    let code = emitted(
        "main {\n    mut list<int> xs ← [1, 2, 3]\n    let (mut list<int>) → void grow ← mut list<int> ys ∴ ys.append(9)\n    grow(mut xs)\n    print xs\n}",
    );
    assert!(
        code.contains(
            "static void f_closure_0(faber_arena *faber_a, void *faber_env, faber_list_i64 *p_ys)"
        ),
        "{code}"
    );
}

#[test]
fn a_closure_over_an_immutable_binding_copies_it_into_an_environment() {
    let code = emitted(
        "main {\n    let int n ← 3\n    let (int) → int add ← int x ∴ x + n\n    print add(1)\n}",
    );
    assert!(code.contains("struct f_closure_0_env"), "{code}");
}

#[test]
fn a_closure_over_a_mutable_binding_is_refused_by_name() {
    assert_eq!(
        rejected(
            "main {\n    mut int n ← 3\n    let (int) → int add ← int x ∴ x + n\n    n ← 4\n    print add(1)\n}"
        ),
        "closure capturing a mutable binding"
    );
}

#[test]
fn a_closure_returned_from_a_function_keeps_its_captures() {
    let code = emitted(
        "fn adder(int n) → (int) → int {\n    return int x → int ∴ x + n\n}\nmain {\n    let (int) → int add ← adder(4)\n    print add(1)\n}",
    );
    assert!(code.contains("struct f_closure_0_env"), "{code}");
}

#[test]
fn a_bool_closure_call_in_a_condition_is_parenthesized() {
    let code = emitted(
        "main {\n    let (int) → bool par ← int x → bool ∴ x % 2 ≡ 0\n    if par(4) {\n        print \"even\"\n    }\n}",
    );
    assert!(code.contains("if ((("), "{code}");
    assert!(code.contains("l_par.env, INT64_C(4))"), "{code}");
}
