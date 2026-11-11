//! File-scope behavior: storage of uncalled functions, the header a signature
//! needs, and module constants that are built at run time.

use crate::test_support::{emitted, inline, program, rejected, rejected_construct};

#[test]
fn failable_function_carries_the_channel() {
    let code = emitted(
        "fn risky(int n) → int ⇥ string {\n    if n ≻ 3 {\n        throw \"too big\"\n    }\n    return n + 1\n}\nfn caller(int n) → int ⇥ string {\n    return risky(n)\n}\nmain {\n    print \"ready\"\n}",
    );
    assert!(code.contains("faber_chan *"), "{code}");
    assert!(code.contains("faber_fail:"), "{code}");
    assert!(code.contains("(faber_chan){true, "), "{code}");
    assert!(code.contains("f_risky(p_n, &faber_t0)"), "{code}");
    assert!(
        code.contains("*faber_e = faber_t0; goto faber_fail;"),
        "{code}"
    );
}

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
fn unreferenced_async_and_promissum_declarations_do_not_block_an_executable() {
    let code = emitted(
        "fn pass_failable(promise<int ⇥ string> pending) → promise<int ⇥ string> {\n    return pending\n}\nfn compute() async → int {\n    return 7\n}\nmain {\n    print \"promissum typus notus\"\n}",
    );
    assert!(code.contains("promissum typus notus"), "{code}");
    assert!(!code.contains("f_pass_failable"), "{code}");
    assert!(!code.contains("f_compute"), "{code}");
}

#[test]
fn a_referenced_async_function_still_has_a_named_c_refusal() {
    let construct = rejected_construct(
        "async_call.fab",
        &crate::test_support::inline(
            "fn compute() async → int {\n    return 7\n}\nmain {\n    let promise<int> result ← compute()\n}",
        ),
    );
    assert_eq!(construct, "async or generator function");
}

#[test]
fn a_function_only_it_calls_is_marked_unused() {
    let code = emitted(
        "fn down(int n) → int {\n    if n ≤ 0 {\n        return 0\n    }\n    return down(n - 1)\n}",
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
fn a_list_constant_is_set_in_main() {
    let code = emitted("const list<int> XS = [1, 2, 3]\nmain {\n    print XS.length()\n}");
    assert!(code.contains("static faber_list_i64 *k_XS;\n"), "{code}");
    let main = code.find("int main(void) {").expect("main");
    let init = code
        .find("    k_XS = faber_list_i64_of(faber_a, 3,")
        .expect("initializer");
    let root = code.find("faber_arena faber_root").expect("root arena");
    assert!(root < init && main < init, "{code}");
}

#[test]
fn a_literal_constant_stays_at_file_scope() {
    let code = emitted("const string GREETING = \"hi\"\nmain {\n    print GREETING\n}");
    assert!(
        code.contains("static const char *const k_GREETING = \"hi\";\n"),
        "{code}"
    );
}

#[test]
fn a_test_function_is_not_part_of_the_program() {
    let code =
        emitted("test \"never emitted\" {\n    assert 1 ≡ 2\n}\nmain {\n    print \"run\"\n}");
    assert!(!code.contains("never"), "{code}");
    assert!(code.contains("printf(\"%s\\n\", \"run\");"), "{code}");
}

#[test]
fn entry_arguments_are_the_text_list_after_the_program_name() {
    let code = emitted("main args args {\n    print args\n}");
    assert!(code.contains("int main(int argc, char **argv) {"), "{code}");
    assert!(
        code.contains("faber_list_text *const l_args = faber_argv_text(faber_a, argc, argv);"),
        "{code}"
    );
}

#[test]
fn an_uncalled_generic_function_is_skipped() {
    // `faber run` runs the entry only; a generic body has no C text until it
    // is instantiated, and one nothing calls contributes nothing.
    let code = emitted("fn id<T>(T x) → T {\n    return x\n}\nmain {\n    print \"ok\"\n}");
    assert!(!code.contains("f_id"), "{code}");
    assert!(code.contains("\"ok\""), "{code}");
}

#[test]
fn an_explicit_generic_identity_call_is_monomorphized_for_c() {
    let code = program(
        "case.fab",
        &inline(
            "fn id<T>(T value) → T {\n    return value\n}\nmain {\n    print id<string>(\"creata\")\n}",
        ),
    );
    assert!(code.contains("static const char *f_id_generic_"), "{code}");
    assert!(code.contains("return p_value;"), "{code}");
    assert!(code.contains("f_id_generic_"), "{code}");
}

#[test]
fn an_explicit_generic_non_identity_call_is_refused_by_name() {
    let construct = rejected(
        "fn first<T>(T x, T y) → T {\n    return x\n}\nmain {\n    print first<string>(\"a\", \"b\")\n}",
    );
    assert_eq!(construct, "generic or propagating call");
}

#[test]
fn an_identity_generic_with_a_declared_default_keeps_the_generic_refusal() {
    let construct =
        rejected("fn id<T = string>(T x) → T {\n    return x\n}\nmain {\n    print id<int>(42)\n}");
    assert_eq!(construct, "generic or propagating call");
}

#[test]
fn a_schema_declaration_has_no_runtime_effect() {
    // `faber run` declares the heading and runs the entry block; the schema
    // itself is compile-time only, and a use of its type is rejected where it
    // is used.
    let code = emitted(
        "schema Persona {\n    column string nomen\n    column int aetas\n}\nmain {\n    print \"schema declared\"\n}",
    );
    assert!(code.contains("\"schema declared\""), "{code}");
    assert!(!code.contains("Persona"), "{code}");
}

#[test]
fn a_mut_scalar_parameter_borrows_the_callers_cell() {
    // `mut int x` is a pointer to the caller's cell: the body reads and stores
    // through it, and a `mut` argument passes the caller's address.
    let code = emitted(
        "fn bump(mut int x) → void {\n    x ← x + 1\n}\nmain {\n    mut int n ← 1\n    bump(mut n)\n    print n\n}",
    );
    assert!(code.contains("static void f_bump(int64_t *p_x)"), "{code}");
    assert!(code.contains("f_bump((&l_n))"), "{code}");
    assert!(code.contains("(*p_x) ="), "{code}");
}

#[test]
fn a_ref_text_parameter_is_the_identity_pointer() {
    // Text is already a `const char *`; a `ref` view passes it unchanged.
    let code =
        emitted("fn show(ref string s) → void {\n    print s\n}\nmain {\n    show(\"hi\")\n}");
    assert!(
        code.contains("static void f_show(const char *p_s)"),
        "{code}"
    );
}

#[test]
fn access_control_annotations_are_ignored() {
    // Visibility metadata has no runtime effect; other annotation families stay refused.
    let code = emitted(
        "class Counter {\n    @ private\n    mut int total = 0\n    @ internal\n    fn add(int value) → void {\n        self.total ← self.total + value\n    }\n}\nmain {\n    print \"ok\"\n}",
    );
    assert!(code.contains("struct g_Counter"), "{code}");
    assert!(code.contains("m_total"), "{code}");
}

#[test]
fn export_annotations_are_ignored_in_standalone_emission() {
    for annotation in ["@ public", "@ public { }"] {
        let code = emitted(&format!(
            "{annotation}\nfn top() → int {{\n    return 1\n}}\nmain {{\n    print top()\n}}"
        ));
        // An export marker alone must not select package linkage.
        assert!(code.contains("static int64_t f_top(void);"), "{code}");
        assert!(code.contains("f_top()"), "{code}");
    }
}

#[test]
fn a_named_function_value_is_a_function_value_over_a_thunk() {
    let code = emitted(
        "fn twice(int n) → int {\n    return n * 2\n}\nfn apply((int) → int f, int n) → int {\n    return f(n)\n}\nmain {\n    let (int) → int g ← twice\n    print g(21)\n    print apply(twice, 5)\n}",
    );
    // A function value is the code and its environment; the named function is reached through
    // a thunk that takes and ignores the environment.
    assert!(code.contains("faber_fn p_f"), "{code}");
    assert!(code.contains("f_thunk_f_twice"), "{code}");
    assert!(code.contains("p_f.env, p_n)"), "{code}");
}

#[test]
fn a_read_is_a_nullable_stdin_line_or_all() {
    let all = emitted("main {\n    let string ∪ none input ← read\n    print input\n}");
    assert!(all.contains("faber_read_all(faber_a)"), "{all}");
    let line = emitted("main {\n    let string ∪ none input ← line\n    print input\n}");
    assert!(line.contains("faber_read_line(faber_a)"), "{line}");
}
