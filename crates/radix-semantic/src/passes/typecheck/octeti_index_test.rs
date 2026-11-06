//! Typecheck pins for unbounded `octeti[i]` and `octeti[lo‥hi]`. A byte list is
//! `lista<b8>`: `buf[i]` is one `b8` (bits are not numbers, ruling B1 of need
//! 6a13d711), `buf[lo‥hi]` is a new byte list.

use crate::test_support;

#[test]
fn octeti_scalar_index_accepts_as_numerus_u8() {
    // The element is a `b8`; a `u8` is reached only by `↦ u8`.
    test_support::assert_accepts("functio at(lista<b8> b, numerus i) → b8 { redde b[i] }");
    test_support::assert_accepts("functio at(lista<b8> b, numerus i) → u8 { redde b[i] ↦ u8 }");
    test_support::assert_rejects_with_issue(
        "functio at(lista<b8> b, numerus i) → u8 { redde b[i] }",
        "return_type_mismatch",
    );
}
