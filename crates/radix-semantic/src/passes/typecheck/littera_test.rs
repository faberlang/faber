//! D10.1–D10.5: `littera` (one Unicode scalar) and raw byte buffers.
//!
//! `ascii[i]`, text iteration, and text cursors bind `littera`; `textus[i]`
//! keeps its `ascii<1>` row while operator fork F5 is held. `ascii<1> →
//! littera → text` widen implicitly, and a raw byte buffer is `list<b8>`. Assertions are structured (issue identity),
//! never rendered prose.

use crate::test_support;

#[test]
fn ascii_scalar_index_binds_character() {
    test_support::assert_accepts_la(
        "functio f(ascii s) → vacuum {
    sit littera c ← s[0]
    nota c
}",
    );
}
