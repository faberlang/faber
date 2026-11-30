//! File-scope behavior: storage of uncalled functions, the header a signature
//! needs, and module constants that are built at run time.

use crate::test_support::{emitted, rejected, rejected_construct};

#[test]
fn scalar_error_channel_is_refused() {
    let construct = rejected_construct(
        "case.fab",
        &crate::test_support::inline(
            "fn risky() → int ⇥ int {\n    return 1\n}\nmain {\n    print \"ready\"\n}",
        ),
    );
    assert_eq!(construct, "scalar error channel type");
}

#[test]
fn an_uncalled_function_is_marked_unused() {
    let code = emitted(
        "fn used() → int {\n    return 1\n}\nfn idle() → int {\n    return 2\n}\nmain {\n    print used()\n}",
    );
    assert!(code.contains("static int64_t f_used(void);\n"), "{code}");
    assert!(
        code.contains("static __attribute__((unused)) int64_t f_idle(void);\n"),
        "{code}"
    );
    assert!(
        code.contains("static __attribute__((unused)) int64_t f_idle(void) {\n"),
        "{code}"
    );
}

#[test]
fn a_future_value_is_not_confused_with_an_awaited_result() {
    let construct = rejected_construct(
        "async_call.fab",
        &crate::test_support::inline(
            "fn compute() async → int {\n    return 7\n}\nmain {\n    let promise<int> result ← compute()\n}",
        ),
    );
    assert_eq!(construct, "async or generator type");
}

#[test]
fn a_function_only_it_calls_is_marked_unused() {
    let code = emitted(
        "fn down(int n) → int {\n    if n ≼ 0 {\n        return 0\n    }\n    return down(n - 1)\n}",
    );
    assert!(
        code.contains("static __attribute__((unused)) int64_t f_down(int64_t);\n"),
        "{code}"
    );
}

#[test]
fn a_result_type_alone_pulls_in_the_header() {
    let code = emitted("fn yes() → bool {\n    return true\n}");
    assert!(code.contains("#include \"faber.h\""), "{code}");
    assert!(
        code.contains("static __attribute__((unused)) bool f_yes(void);\n"),
        "{code}"
    );
}

#[test]
fn a_two_parameter_generic_call_is_specialized_per_argument_list() {
    let code = emitted(
        "fn first<T>(T x, T y) → T {\n    return x\n}\nmain {\n    print first<string>(\"a\", \"b\")\n}",
    );
    // The call's concrete argument spells both parameters in one specialized copy.
    assert!(
        code.contains("f_first(const char *p_x, const char *p_y)"),
        "{code}"
    );
    assert!(code.contains("return p_x;"), "{code}");
}

#[test]
fn an_identity_generic_with_a_declared_default_keeps_the_generic_refusal() {
    let construct =
        rejected("fn id<T = string>(T x) → T {\n    return x\n}\nmain {\n    print id<int>(42)\n}");
    assert_eq!(construct, "generic or propagating call");
}
