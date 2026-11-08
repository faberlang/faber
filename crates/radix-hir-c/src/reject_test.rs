//! Rejection tests: each construct outside the subset fails by name, and the
//! test asserts the `issue`, `target` and `construct` facts, never message text.

use crate::test_support::{emitted, rejected};

#[test]
fn integer_beyond_the_representation_cap() {
    assert_eq!(
        rejected("main {\n    let int a ← 9223372036854775807\n    print a * a\n}"),
        "integer constant beyond the 64-bit representation cap"
    );
}

// A constant zero divisor is a run-time fault, not an emission refusal: the
// runner runs the division and reports it (corpus/behavior/numerus-faults).
#[test]
fn integer_division_by_zero_reaches_the_runtime_helper() {
    assert!(
        emitted("main {\n    print 7 / 0\n}").contains("faber_div("),
        "{}",
        emitted("main {\n    print 7 / 0\n}")
    );
}

#[test]
fn integer_remainder_by_zero_reaches_the_runtime_helper() {
    assert!(
        emitted("main {\n    print 7 % 0\n}").contains("faber_rem("),
        "{}",
        emitted("main {\n    print 7 % 0\n}")
    );
}

#[test]
fn integer_division_by_zero_local_reaches_the_runtime_helper() {
    let source = "main {\n    let int z ← 0\n    print 7 / z\n}";
    assert!(
        emitted(source).contains("faber_div("),
        "{}",
        emitted(source)
    );
}

#[test]
fn policy_float_type() {
    assert_eq!(
        rejected("main {\n    let saturating<f64> x ← 1.0\n    print x\n}"),
        "wrapping, saturating, or policy numeric type"
    );
}

/// `inf` needs an arena-backed bignum (goal unit C6); until then it is named.
#[test]
fn unbounded_integer_type() {
    assert_eq!(
        rejected("main {\n    mut inf n ← 5\n    print n\n}"),
        "unbounded integer type (inf)"
    );
}

#[test]
fn generic_function() {
    assert_eq!(
        rejected("fn id<T>(T x) → T {\n    return x\n}\nmain {\n    print id(1)\n}"),
        "generic function"
    );
}

/// The C target has no erased-interface ABI or vtable lowering; retain the named
/// refusal for a call dispatched through an interface-typed parameter.
#[test]
fn interface_dispatch_parameter() {
    assert_eq!(
        rejected(
            "interface Nominatum {\n    fn plenum() → string\n}\nclass Civis implements Nominatum {\n    mut string nomen\n    fn plenum() → string {\n        return self.nomen\n    }\n}\nfn nomen_of(Nominatum civis) → string {\n    return civis.plenum()\n}\nmain {\n    let Civis civis ← Civis { nomen = \"Aurelia\" }\n    print nomen_of(civis)\n}"
        ),
        "interface type"
    );
}

/// C has no generic function ABI, and this backend does not monomorphize bounded
/// functions at their call sites; keep the construct rejected by name.
#[test]
fn bounded_generic_intersection_function() {
    assert_eq!(
        rejected(
            "interface A {\n    fn a() → int\n}\ninterface B {\n    fn b() → int\n}\nclass C implements A, B {\n    fn a() → int {\n        return 1\n    }\n    fn b() → int {\n        return 2\n    }\n}\nfn both<T implements A ∩ B>(T x) → int {\n    return x.a() + x.b()\n}\nmain {\n    print both(C {})\n}"
        ),
        "generic function"
    );
}

#[test]
fn nested_list_type() {
    // A nested list emits through its own family (see `list_test`), but its
    // display has no runtime row: the construct stays refused by name.
    assert_eq!(
        rejected("main {\n    let list<list<int>> grid ← [[1], [2]]\n    print grid\n}"),
        "display of a nested list"
    );
}

/// `mut string` would need a pointer to the caller's pointer; a `ref` text is
/// the identity pointer and a `ref`/`mut` scalar borrows the caller's cell.
#[test]
fn access_marker_on_a_text_pointer() {
    assert_eq!(
        rejected(
            "fn put(mut string s) {\n    s ← \"b\"\n}\nmain {\n    mut string x ← \"a\"\n    put(mut x)\n}"
        ),
        "parameter access marker on a scalar, own, or axis"
    );
}

#[test]
fn optional_elements_other_than_integer_remain_refused() {
    assert_eq!(
        rejected(
            "main {\n    let list<string ∪ none> xs ← [null, \"value\"]\n    print xs.length()\n}"
        ),
        "list of optionals"
    );
}

/// Optional element reads need the LG2 nullable-query implementation.
#[test]
fn optional_index_of_a_class_list_is_refused() {
    assert_eq!(
        rejected(
            "class P {\n    mut int x = 0\n}\nmain {\n    let list<P> ps ← [{ x = 1 }]\n    let P ∪ none first ← ps?[0]\n    print first\n}"
        ),
        "optional index on a list of genus"
    );
}

/// R7 list copy is still refused until the list family clones each genus.
#[test]
fn copying_a_list_of_class_is_refused() {
    assert_eq!(
        rejected(
            "class P {\n    mut int x = 0\n}\nmain {\n    let list<P> ps ← [{ x = 1 }]\n    let list<P> duplicate ← copy ps\n    print duplicate.length()\n}"
        ),
        "copy of a list of genus"
    );
}
