//! Closures: a synthesized top-level function per closure, whose value is a `faber_fn`
//! (code plus environment). A closure over immutable enclosing bindings copies them into an
//! environment; one over a mutable binding is refused by name.

use crate::test_support::{emitted, program, rejected};

#[test]
fn a_nullary_void_closure_requests_the_runtime_header() {
    let code = program(
        "nullary-void-closure.fab",
        &crate::test_support::inline(
            "main {\n    let () → void ping ← () → void ∴ do {}\n    ping()\n}",
        ),
    );
    assert!(code.contains("((faber_fn){"), "{code}");
    assert!(code.contains(", NULL}"), "{code}");
    assert!(code.contains("#include \"faber.h\""), "{code}");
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
fn effectful_function_factories_are_bound_in_argument_order() {
    let code = emitted(
        "fn make_one() → (int) → int {\n    print \"one\"\n    return int x ∴ x + 1\n}\nfn make_two() → (int) → int {\n    print \"two\"\n    return int x ∴ x + 2\n}\nfn apply((int) → int first, (int) → int second) → int {\n    return first(0) + second(0)\n}\nmain {\n    print apply(make_one(), make_two())\n}",
    );
    let first = code
        .find(" = f_make_one(")
        .unwrap_or_else(|| panic!("first factory is not bound:\n{code}"));
    let second = code
        .find(" = f_make_two(")
        .unwrap_or_else(|| panic!("second factory is not bound:\n{code}"));
    let first_type = code[..first]
        .rfind("faber_fn ")
        .expect("first factory temporary has the function carrier");
    let second_type = code[..second]
        .rfind("faber_fn ")
        .expect("second factory temporary has the function carrier");
    let first_temp = &code[first_type + "faber_fn ".len()..first];
    let second_temp = &code[second_type + "faber_fn ".len()..second];
    assert!(first < second, "{code}");
    assert!(
        code.contains(&format!("f_apply({first_temp}, {second_temp})")),
        "{code}"
    );
}

