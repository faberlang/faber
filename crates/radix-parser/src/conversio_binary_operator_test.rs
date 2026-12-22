//! G-S3-7: a binary operator of a closed tier after a conversion fold.
//!
//! Contract: the `↦` fold sits above the range tier, so a multiplicative or
//! additive operator after a conversion (`x ↦ fractus / 2.0`) cannot bind and
//! is refused by name (`PARSE030.conversio_before_binary_operator`) with the
//! parenthesized spelling as help, never as a bare `expected_expression` or a
//! call-arguments error. Tiers above the fold stay legal: comparisons
//! (`(x ↦ signed) ≻ 0`), shifts, and bitwise operators consume their operators
//! after a conversion without a diagnostic. Sources use the `la` reader pack
//! like the other parser tests (`fractus`, `signed` are that pack's spellings);
//! an en source behaves identically for its own type spellings.

use crate::test_support::parse_ok_la;

#[test]
fn multiplicative_after_conversion_is_refused_by_name() {
    for source in [
        "sit _ n ← s ↦ fractus / 2.0",
        "sit _ n ← s ↦ fractus * 2.0",
        "sit _ n ← s ↦ fractus ÷ 2.0",
        "sit _ n ← s ↦ fractus + 2.0",
        "sit _ n ← s ↦ fractus - 2.0",
    ] {
        crate::test_support::assert_parse_error_id_la(
            source,
            radix_diagnostics::DiagnosticId::ConversionBeforeBinaryOperator,
        );
    }
}

#[test]
fn parenthesized_conversion_takes_the_operator() {
    let _ = parse_ok_la("sit _ n ← (s ↦ fractus) / 2.0");
    let _ = parse_ok_la("sit _ n ← (s ↦ fractus) + 2.0");
}

#[test]
fn comparison_after_conversion_stays_legal() {
    let _ = parse_ok_la("sit _ b ← (s ↦ signatus) ≻ 0");
    let _ = parse_ok_la("sit _ b ← (s ↦ signatus) ≡ 0");
}
