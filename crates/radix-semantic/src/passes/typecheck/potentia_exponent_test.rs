//! F9 ruling 28: a negative `power` exponent on an integer receiver is a
//! compile error when the exponent is a constant, and never an error on a
//! `fractus` receiver (IEEE `pow`).

use super::test_support::assert_rejects_with_id_la;

#[test]
fn constant_negative_exponent_on_an_integer_receiver_is_a_compile_error() {
    for source in [
        "incipit {\nnota 2.power(-1)\n}\n",
        "incipit {\nsit signatus two ← 2\nnota two.power(-1)\n}\n",
        "incipit {\nsit u8 two ← 2\nnota two.power(-3)\n}\n",
        "incipit {\nsit i16 two ← 2\nnota two.power(1 - 2)\n}\n",
    ] {
        assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::PowerExponentNegative,
        );
    }
}
