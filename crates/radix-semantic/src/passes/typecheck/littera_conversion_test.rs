//! D10.6: `littera` means a one-letter string, so its conversions are text
//! conversions. A number converted to any text type is its digits; the code
//! point is reached only through the `Code` hint. Failable rows follow D17
//! (`⇥` propagation or `⊥` default): a bare failable row inside a function
//! whose channel is not text is rejected with the conversion channel issue,
//! while an infallible row is accepted there. Assertions are structured.

use crate::test_support;

// --- n ↦ ascii: digits, never fails ---------------------------------------

// --- n ↦ littera: one digit, fails outside 0–9 ----------------------------

// --- littera ↦ number: parse the digit, fails otherwise -------------------

// --- littera ↦ text: one-letter string, never fails ----------------------

// --- text ↦ littera: the only letter, fails unless exactly one -----------

// --- bytes ↦ text / ascii: failable decode (already shipped) ------------

// --- Code hint: code points --------------------------------------------------

/// `Code` is a `via` hint word only (D11.9): it names no type, so outside a
/// `↦` conversion it is an unknown type name, bare or as a type argument.
#[test]
fn code_is_not_a_declaration_type() {
    test_support::assert_rejects_with_issue(
        "functio f(Code c) → vacuum { nota c }",
        "unknown_type",
    );
    test_support::assert_rejects_with_issue(
        "functio f(littera<Code> c) → vacuum { nota c }",
        "unknown_type",
    );
}
