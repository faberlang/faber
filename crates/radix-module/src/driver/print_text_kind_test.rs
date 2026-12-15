//! Runner proofs for the pr4 print rule: inside a composite a `littera` (char)
//! prints single-quoted and every `ascii` / `ascii<N>` value prints
//! double-quoted (design note makes `ascii<1>` a string, not the character type), so
//! the quotes follow the STATIC type, never the value's width. A top-level
//! scalar still prints its bare value (design note).

use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

fn run_en(body: &str) -> Vec<String> {
    let source = format!("+++\nlocale = \"en\"\n+++\n{body}");
    run_source_clif_jit(&ClifRunRequest::new("test.fab", source))
        .assert_ok()
        .to_vec()
}

#[test]
fn interpolated_lists_quote_like_print() {
    let out = run_en(
        "main {
    let list<char> cs ← ['x']
    let list<ascii> us ← ['q']
    print \"§ §\"(cs, us)
}
",
    );
    assert_eq!(out, [r#"['x'] ["q"]"#]);
}
