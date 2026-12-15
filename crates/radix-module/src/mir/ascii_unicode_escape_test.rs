#![cfg(all(feature = "mir-clif", feature = "private-tests"))]
//! prior work, point A: an `ascii` literal decodes its escapes on the CLIF
//! JIT exactly as it does for the typechecker, through the one lexer decoder.

use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

fn run(body: &str) -> Vec<String> {
    let source = format!("incipit {{\n{body}\n}}\n");
    let out = run_source_clif_jit(&ClifRunRequest::latin("ascii-unicode-escape.fab", source));
    out.assert_ok().to_vec()
}

#[test]
fn unicode_control_escape_prints_the_scalar() {
    assert_eq!(run(r#"nota '\u{1B}'"#), ["\u{1b}"]);
}
