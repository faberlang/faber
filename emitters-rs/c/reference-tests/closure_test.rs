//! Closures: a synthesized top-level function per closure, whose value is a `faber_fn`
//! (code plus environment). A closure over immutable enclosing bindings copies them into an
//! environment; a closure over a `mut` local shares an arena-boxed cell, while a captured loop
//! binder or reference parameter is refused by name.

use crate::test_support::{emitted, program, rejected, run_c};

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
fn a_closure_captures_an_immutable_enclosing_binding_by_value() {
    let source =
        "main {\n    let int n ← 3\n    let (int) → int add ← int x ∴ x + n\n    print add(1)\n}";
    let code = program(
        "immutable-capture.fab",
        &crate::test_support::inline(source),
    );
    assert!(code.contains("((faber_fn){"), "{code}");
    assert!(code.contains(", faber_t"), "{code}");
    assert!(
        code.contains("faber_alloc(faber_a, sizeof *faber_t"),
        "{code}"
    );
    assert!(code.contains("->c0 = l_n;"), "{code}");
    assert_eq!(run_c(source), "4\n");
}

#[test]
fn a_composed_closure_captures_both_function_values() {
    let code = program(
        "composed-capture.fab",
        &crate::test_support::inline(
            "fn compose((int) → int first, (int) → int second) → (int) → int {\n    return int x → int ∴ second(first(x))\n}\nmain {\n    let (int) → int shift ← int x ∴ x + 7\n    let (int) → int scale ← int x ∴ x * 2\n    let (int) → int combined ← compose(shift, scale)\n    print combined(3)\n}",
        ),
    );
    assert!(code.contains("((faber_fn){"), "{code}");
    assert!(code.contains(", faber_t"), "{code}");
    assert!(
        code.contains("faber_alloc(faber_a, sizeof *faber_t"),
        "{code}"
    );
    assert!(code.contains("->c0 = p_first;"), "{code}");
    assert!(code.contains("->c1 = p_second;"), "{code}");
}

#[test]
fn an_outer_write_to_a_captured_cell_is_seen_inside() {
    let source = "main {\n    mut int n ← 1\n    let () → int peek ← () → int ∴ n\n    n ← 5\n    print peek()\n}";
    let code = program("outer-write-cell.fab", &crate::test_support::inline(source));
    assert!(
        code.contains("int64_t *l_n = faber_alloc(faber_a, sizeof *l_n);"),
        "{code}"
    );
    assert_eq!(run_c(source), "5\n");
}

#[test]
fn a_write_to_a_captured_cell_is_seen_outside() {
    let source = "main {\n    mut int n ← 0\n    let () → void bump ← () → void ∴ do {\n        n ← n + 1\n    }\n    bump()\n    bump()\n    print n\n}";
    assert_eq!(run_c(source), "2\n");
}

#[test]
fn an_escaping_counter_keeps_its_cell_alive() {
    let source = "fn counter() → () → int {\n    mut int c ← 0\n    return () → int ∴ do {\n        c ← c + 1\n        return c\n    }\n}\nmain {\n    let () → int k ← counter()\n    let () → int j ← counter()\n    print k()\n    print k()\n    print j()\n}";
    assert_eq!(run_c(source), "1\n2\n1\n");
}

#[test]
fn a_captured_cell_passes_as_a_mut_argument() {
    let source = "fn add_one(mut int n) → void {\n    n ← n + 1\n}\nmain {\n    mut int total ← 10\n    let () → int step ← () → int ∴ do {\n        add_one(mut total)\n        return total\n    }\n    print step()\n    print step()\n    print total\n}";
    assert_eq!(run_c(source), "11\n12\n12\n");
}

#[test]
fn a_captured_genus_cell_keeps_its_field_writes() {
    let source = "class Counter {\n    mut int n\n}\nmain {\n    mut Counter c ← Counter { n = 0 }\n    let () → int bump ← () → int ∴ do {\n        c.n ← c.n + 1\n        return c.n\n    }\n    print bump()\n    print bump()\n    print c.n\n}";
    assert_eq!(run_c(source), "1\n2\n2\n");
}

#[test]
fn a_captured_genus_cell_passes_as_a_mut_argument() {
    let source = "class Counter {\n    mut int n\n}\nfn reset(mut Counter c) → void {\n    c.n ← 0\n}\nmain {\n    mut Counter c ← Counter { n = 7 }\n    let () → void clear ← () → void ∴ do {\n        reset(mut c)\n    }\n    clear()\n    print c.n\n}";
    assert_eq!(run_c(source), "0\n");
}

#[test]
fn a_nested_closure_shares_the_same_cell() {
    let source = "main {\n    mut int n ← 1\n    let () → int step ← () → int ∴ do {\n        let () → void bump ← () → void ∴ do {\n            n ← n + 1\n        }\n        bump()\n        return n\n    }\n    print step()\n    print step()\n    print n\n}";
    assert_eq!(run_c(source), "2\n3\n3\n");
}

#[test]
fn an_increment_of_a_captured_cell_writes_through_the_pointer() {
    let source = "main {\n    mut int n ← 0\n    let () → void up ← () → void ∴ do {\n        n↑\n    }\n    up()\n    print n\n}";
    assert_eq!(run_c(source), "1\n");
}

#[test]
fn two_closures_share_one_captured_cell() {
    let source = "main {\n    mut int n ← 0\n    let () → void up ← () → void ∴ do {\n        n ← n + 1\n    }\n    let () → int read ← () → int ∴ n\n    up()\n    up()\n    print read()\n}";
    assert_eq!(run_c(source), "2\n");
}

#[test]
fn a_captured_mutable_list_cell_appends_through_the_pointer() {
    let source = "main {\n    mut list<int> xs ← []\n    let () → void add ← () → void ∴ do {\n        xs.append(7)\n    }\n    add()\n    add()\n    print xs\n}";
    assert_eq!(run_c(source), "[7, 7]\n");
}

#[test]
fn a_captured_list_cell_passes_as_a_mut_argument() {
    let source = "fn note_length(mut list<int> xs) → void {\n    xs.append(xs.length())\n}\nmain {\n    mut list<int> seen ← []\n    let () → void note ← () → void ∴ do {\n        note_length(mut seen)\n        note_length(mut seen)\n    }\n    note()\n    print seen\n}";
    assert_eq!(run_c(source), "[0, 1]\n");
}

#[test]
fn a_closure_over_a_mutable_loop_binder_is_refused_by_name() {
    assert_eq!(
        rejected(
            "main {\n    let list<int> xs ← [1, 2, 3]\n    for from xs let mut x {\n        let (int) → int bump ← int n → int ∴ n + x\n        print bump(10)\n    }\n}"
        ),
        "closure capturing a mutable binding"
    );
}

#[test]
fn a_closure_over_a_reference_parameter_is_refused_by_name() {
    assert_eq!(
        rejected(
            "fn keep(ref int n) → () → void {\n    return () → void ∴ do {\n        print n\n    }\n}\nmain {\n    mut int x ← 1\n    let () → void show ← keep(ref x)\n    show()\n}"
        ),
        "closure capturing a reference parameter"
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

#[test]
fn a_closure_over_a_mut_tensor_parameter_snapshots_the_handle_it_names() {
    let source = "fn keep(mut tf32[2] b) → void {\n    let () → void show ← () → void ∴ do {\n        print b[[0]]\n    }\n    b ← empty\n    b[[0]] ← 9.0\n    show()\n}\nmain {\n    let list<f32> flat ← [1.0, 2.0]\n    mut tf32[2] g ← flat ↦ tensor<f32, [2]>\n    keep(mut g)\n    print g[[0]]\n}";
    // A `mut` tensor parameter is a caller-handle pointer, but a closure capture
    // copies the handle it names, so a later rebind in the callee leaves it alone.
    assert_eq!(run_c(source), "1.0\n9.0\n");
}
