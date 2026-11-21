//! Range loops and the output kinds that share a statement position.

use crate::test_support::emitted;

#[test]
fn an_inclusive_walk_to_the_cap_uses_the_checked_native_counter() {
    // The checked update holds at the endpoint instead of overflowing after it.
    let code = emitted("main {\n    for range 0…9223372036854775807 let i {\n    }\n}");
    assert!(code.contains("for (int64_t faber_r0"), "{code}");
    assert!(
        code.contains("faber_range_advance_i64(faber_r0, (int64_t)faber_e0, (int64_t)1, faber_u0, 1, &faber_done0)"),
        "{code}"
    );
}

