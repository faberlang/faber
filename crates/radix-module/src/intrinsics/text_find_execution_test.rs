#![cfg(all(feature = "mir-clif", feature = "private-tests"))]
//! Exercise the checked-source to CLIF JIT path using the shared corpus cases.

use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

#[test]
fn text_find_clif_jit_executes_corpus_cases() {
    for (name, source) in [
        (
            "english",
            include_str!("../../../../corpus/behavior/text-find/english/main.fab"),
        ),
        ("latin", include_str!("../../../../corpus/behavior/text-find/latin/main.fab")),
    ] {
        let (source, expected) = source
            .split_once("\n+++ text stdout\n")
            .expect("corpus stdout section");
        let expected: Vec<&str> = expected.lines().collect();
        let out = run_source_clif_jit(&ClifRunRequest::new(format!("{name}.fab"), source));
        assert_eq!(out.assert_ok(), expected.as_slice(), "{name}");
    }
}
