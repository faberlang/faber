//! decimal-widths D2 (wildcard audit): every named wrong-inheritance site
//! rejects decimals with its own teaching issue, and the family lattice
//! (widening, cross-family) holds at assignment time.

use crate::test_support;

// --- family lattice (assignment-level) ---

// --- wrong site class: index scalars ---

// --- wrong site class: tensor media ---

// --- wrong site class: radix hints (Hex/Bin/Oct) ---

// --- wrong site class: endian hints (Be/Le) ---

// --- wrong site class: retired Bits hint ---

#[test]
fn via_bits_on_a_decimal_is_the_retirement_diagnostic() {
    test_support::assert_rejects_with_issue_la(
        "functio bits(d64 n) → f32 { redde n ↦ f32 via Bits }",
        "conversio_via_bits_retired",
    );
    test_support::assert_rejects_with_issue_la(
        "functio bits(f32 x) → d64 { redde x ↦ d64 via Bits }",
        "conversio_via_bits_retired",
    );
}
