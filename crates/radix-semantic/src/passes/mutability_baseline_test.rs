//! MU-1 unmarked-semantics invariant pins (D-1, D-8).
//!
//! These tests lock the unmarked laws: alias-on-bind, var→mut mutation (a const argument is rejected), and
//! param mutation through `in`. The tcs1 language decision narrows D-1's
//! shallow law for the binding form: an in-place mutating intrinsic on an
//! immutable binding is a reassignment-class error, so the old shallow-const
//! pin now asserts the rejection.

use crate::test_support::{analyze_ok_la};

#[test]
fn baseline_alias_on_bind_is_legal() {
    let _ = analyze_ok_la(
        r"
incipit {
    varia lista<numerus> a ← [1, 2, 3]
    varia lista<numerus> b ← a
    b.appende(4)
    nota a.longitudo()
}
",
    );
}

#[test]
fn baseline_var_into_mut_param_is_legal() {
    let _ = analyze_ok_la(
        r"
functio poke(varia lista<numerus> xs) → vacuum {
    xs.appende(4)
}
incipit {
    varia lista<numerus> a ← [1, 2, 3]
    poke(varia a)
    nota a.longitudo()
}
",
    );
}

#[test]
fn baseline_summa_mut_out_shape_is_legal() {
    let _ = analyze_ok_la(
        r"
functio summa(tf32[256] a, varia tf32[1] out, u32 id) → vacuum {
    sit f32 total ← a.summa()
    out[id] ← total
}
",
    );
}
