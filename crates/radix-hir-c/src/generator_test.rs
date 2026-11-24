use crate::test_support::{program, rejected_construct};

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
fn plain_sync_generator_stays_closed_until_frame_lowering_exists() {
    let construct = rejected_construct(
        "sync-generator.fab",
        "fn values() generator → int { yield 1 }\nmain { values() }",
    );
    assert_eq!(construct, "sync generator frame lowering");
}
