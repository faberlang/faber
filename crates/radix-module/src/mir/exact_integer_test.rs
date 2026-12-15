#![cfg(all(feature = "mir-clif", feature = "private-tests"))]
//! d11-6 U5: exact integers, floor division, shifts, `∼`, store policies and
//! exact cross-family comparison, end to end through the CLIF JIT.

use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

#[test]
fn inferred_slot_trap_names_the_source_expression() {
    // ruling 19(i): the message points at the inferring expression.
    let source = "incipit {\nvaria u8 a ← 200\nvaria _ total ← a + 1\ntotal ← total + 100000\n}\n";
    let out = run_source_clif_jit(&ClifRunRequest::latin("exact.fab", source));
    assert!(!out.compile_failed, "unexpected compile error: {}", out.stderr);
    assert_eq!(out.exit_code, Some(70), "expected trap exit 70, stderr: {}", out.stderr);
    assert!(out.stderr.contains("inferred"), "{}", out.stderr);
    assert!(out.stderr.contains("from `a + 1`"), "{}", out.stderr);
    assert!(!out.stderr.contains("bytes"), "{}", out.stderr);
}
