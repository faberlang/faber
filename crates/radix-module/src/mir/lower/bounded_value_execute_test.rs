#![cfg(feature = "private-tests")]
//! Executes the bounded-value copy fixtures on the linked CLIF JIT.
//!
//! `bytes-copy-bidirectional` copies a bounded byte list and mutates both
//! sides, and `record-copy-with-changes` rebuilds a record with an inherited
//! bounded field and mutates it through mutable class conversions. Both must
//! print their whole oracles on the default JIT runtime, so a backend that
//! drops the copy `duplicate`, aliases the copied buffer, or refuses the
//! record-copy boundary fails here before the nightly corpus run (need 9619).

use super::bounded_acquisition_execute_tests::fixture_execute_clif_jit;

#[test]
fn bounded_value_bytes_copy_bidirectional_execute_clif_jit() {
    const FIXTURE: &str =
        include_str!("../../../../../corpus/behavior/bounded-value/bytes-copy-bidirectional/main.fab");
    let (_, expected) = FIXTURE.split_once("\n+++ text stdout\n").unwrap();
    let program_stdout = fixture_execute_clif_jit(
        "RADIX_BOUNDED_BYTES_COPY_CHILD",
        "mir::lower::bounded_value_execute_tests::bounded_value_bytes_copy_bidirectional_execute_clif_jit",
        FIXTURE,
    );
    assert_eq!(program_stdout, expected);
}

#[test]
fn bounded_value_record_copy_with_changes_execute_clif_jit() {
    const FIXTURE: &str =
        include_str!("../../../../../corpus/behavior/bounded-value/record-copy-with-changes/main.fab");
    let (_, expected) = FIXTURE.split_once("\n+++ text stdout\n").unwrap();
    let program_stdout = fixture_execute_clif_jit(
        "RADIX_RECORD_COPY_WITH_CHANGES_CHILD",
        "mir::lower::bounded_value_execute_tests::bounded_value_record_copy_with_changes_execute_clif_jit",
        FIXTURE,
    );
    assert_eq!(program_stdout, expected);
}
