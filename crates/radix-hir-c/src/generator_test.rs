use crate::test_support::{program, rejected_construct, run_c};

#[test]
fn async_generator_has_a_named_refusal() {
    let construct = rejected_construct(
        "async-generator.fab",
        "fn values() async generator → int { yield 1 }\nmain { values() }",
    );
    assert_eq!(construct, "async generator function");
}

#[test]
fn generator_method_has_a_named_refusal() {
    let construct = rejected_construct(
        "generator-method.fab",
        "class Source { fn values() generator → int { yield 1 } }\nmain {}",
    );
    assert_eq!(construct, "generator method");
}

#[test]
fn failable_generator_has_a_named_refusal() {
    let construct = rejected_construct(
        "failable-generator.fab",
        "fn values() generator → int ⇥ string { yield 1 }\nmain { values() }",
    );
    assert_eq!(construct, "failable generator");
}

#[test]
fn reference_parameter_generator_has_a_named_refusal() {
    let construct = rejected_construct(
        "reference-generator.fab",
        "fn values(ref int n) generator → int { yield n }\nmain {\n    let int n ← 0\n    values(n)\n}",
    );
    assert_eq!(construct, "generator with a reference parameter");
}

#[test]
fn mutable_reference_parameter_generator_has_a_named_refusal() {
    let construct = rejected_construct(
        "mutable-reference-generator.fab",
        "fn values(mut int n) generator → int { yield n }\nmain {\n    mut int n ← 0\n    values(mut n)\n}",
    );
    assert_eq!(construct, "generator with a reference parameter");
}

#[test]
fn ordinary_mutable_reference_parameter_remains_supported() {
    let code = program(
        "ordinary-reference.fab",
        "fn increment(mut int n) → int {\n    n ← n + 1\n    return n\n}\nmain {\n    mut int n ← 0\n    print increment(mut n)\n}",
    );
    assert!(code.contains("f_increment"));
}

#[test]
fn yield_inside_match_has_a_named_refusal() {
    let construct = rejected_construct(
        "yield-in-match.fab",
        "fn values() generator → int {\n    let int n ← 1\n    match n {\n        case _ { yield n }\n    }\n}\nmain { for from values() let value {} }",
    );
    assert_eq!(construct, "yield inside match");
}

#[test]
fn yield_in_from_loop_inside_if_then_has_a_named_refusal() {
    let construct = rejected_construct(
        "yield-in-from-loop-inside-if-then.fab",
        "fn values() generator → int {\n    let list<int> xs ← [1, 2]\n    if true {\n        for from xs let n { yield n }\n    }\n}\nmain { for from values() let value {} }",
    );
    assert_eq!(construct, "yield inside iteration loop");
}

#[test]
fn yield_in_from_loop_inside_if_else_has_a_named_refusal() {
    let construct = rejected_construct(
        "yield-in-from-loop-inside-if-else.fab",
        "fn values() generator → int {\n    let list<int> xs ← [1, 2]\n    if false {} else {\n        for from xs let n { yield n }\n    }\n}\nmain { for from values() let value {} }",
    );
    assert_eq!(construct, "yield inside iteration loop");
}

#[test]
fn closure_in_generator_body_has_a_named_refusal() {
    let construct = rejected_construct(
        "closure-in-generator.fab",
        "fn values() generator → int {\n    let () → void noop ← () → void ∴ do {}\n    yield 1\n}\nmain { for from values() let value {} }",
    );
    assert_eq!(construct, "closure in a generator body");
}

#[test]
fn generator_consuming_a_generator_has_a_named_refusal() {
    let construct = rejected_construct(
        "generator-consuming-generator.fab",
        "fn values() generator → int {\n    for from source() let n { yield n }\n}\nfn source() generator → int { yield 1 }\nmain { for from values() let value {} }",
    );
    assert_eq!(construct, "generator consuming a generator");
}

#[test]
fn direct_generator_call_outside_for_from_has_a_named_refusal() {
    let construct = rejected_construct(
        "generator-call-outside-for-from.fab",
        "fn values() generator → int { yield 1 }\nmain { values() }",
    );
    assert_eq!(construct, "generator call outside for from");
}

#[test]
fn ordinary_cursor_value_binding_stays_refused() {
    let construct = rejected_construct(
        "cursor-value.fab",
        "fn values() generator → int { yield 1 }\nmain { let iterator<int> x ← values() }",
    );
    assert_eq!(construct, "async or generator type");
}

#[test]
fn generator_emits_persistent_frame_fields_and_resume_switch() {
    let code = program(
        "generator-frame.fab",
        "fn values(int start) generator → int {\n    mut int n ← start\n    for range 0 ‥ 2 let i { yield n + i }\n}\nmain { for from values(4) let n { print n } }",
    );
    assert!(code.contains("typedef struct {\n    int32_t state;"));
    assert!(code.contains("f_values_frame"));
    assert!(code.contains("f_values_init("));
    assert!(code.contains("f_values_resume("));
    assert!(code.contains("switch (faber_g->state)"));
    for field in ["p_start", "l_n", "faber_a", "faber_e", "faber_r", "l_i"] {
        assert!(
            code.contains(field),
            "missing frame storage for {field}:\n{code}"
        );
    }
}

#[test]
fn generator_prototypes_carry_one_semicolon_each() {
    let code = program(
        "generator-prototype.fab",
        "fn values() generator → int { yield 1 }\nmain { for from values() let n { print n } }",
    );
    let init = code
        .lines()
        .find(|line| line.contains("f_values_init(") && line.ends_with(';'));
    let resume = code
        .lines()
        .find(|line| line.contains("f_values_resume(") && line.ends_with(';'));
    assert!(
        init.is_some() && resume.is_some(),
        "missing prototype lines:\n{code}"
    );
    for line in [init.unwrap(), resume.unwrap()] {
        assert!(!line.contains(";;"), "doubled semicolon in {line}");
    }
    // The `for (;;)` resume loop is the only legitimate doubled semicolon.
    let doubled = code
        .lines()
        .filter(|line| line.contains(";;") && !line.contains("for (;;)"))
        .collect::<Vec<_>>();
    assert!(
        doubled.is_empty(),
        "doubled semicolons outside the resume loop:\n{}",
        doubled.join("\n")
    );
}

#[test]
fn sync_generator_interleaves_with_consumer() {
    assert_eq!(
        run_c(
            "fn three() generator → int {\n    for range 0 ‥ 3 let i {\n        print \"produce §\"(i)\n        yield i\n    }\n}\nmain { for from three() let n { print \"consume §\"(n) } }"
        ),
        "produce 0\nconsume 0\nproduce 1\nconsume 1\nproduce 2\nconsume 2\n",
    );
}

#[test]
fn infinite_sync_generator_terminates_after_consumer_break() {
    assert_eq!(
        run_c(
            "fn naturals() generator → int {\n    mut int i ← 0\n    while true {\n        print \"produce §\"(i)\n        yield i\n        i ← i + 1\n    }\n}\nmain {\n    for from naturals() let n {\n        print \"consume §\"(n)\n        if n ≥ 1 { break }\n    }\n    print \"done\"\n}"
        ),
        "produce 0\nconsume 0\nproduce 1\nconsume 1\ndone\n",
    );
}

#[test]
fn generator_parameter_and_yield_nested_in_range_and_while_resume() {
    assert_eq!(
        run_c(
            "fn values(int base) generator → int {\n    mut int row ← 0\n    while row ≺ 2 {\n        for range 0 ‥ 2 let column { yield base + row * 10 + column }\n        row ← row + 1\n    }\n}\nmain { for from values(3) let n { print n } }"
        ),
        "3\n4\n13\n14\n",
    );
}
