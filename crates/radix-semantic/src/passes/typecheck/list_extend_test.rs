//! Contracts for the list join `extende` (en `extend`): one list of the
//! receiver's element type appended in place to a plain `lista<T>` receiver.

use crate::test_support::{assert_rejects_with_issue_la};

#[test]
fn extende_rejects_a_different_element_type() {
    assert_rejects_with_issue_la(
        r"functio bad(lista<textus> names) → lista<numerus> {
    varia lista<numerus> out ← vacua
    out.extende(names)
    redde out
}",
        "argument_type_mismatch",
    );
    // A bounded byte buffer carries raw bytes (`b8`), not the numeric `u8`.
    assert_rejects_with_issue_la(
        r"functio bad(lista<b8, magnitudo 4> part) → lista<u8> {
    varia lista<u8> out ← vacua
    out.extende(part)
    redde out
}",
        "argument_type_mismatch",
    );
}

