//! MU-7 `copy` acquisition pins.
//!
//! Copy binds and copy parameters acquire fresh own values while leaving their
//! sources usable. Own transfer remains consuming, and nested markers stay
//! rejected at the type boundary.

use crate::test_support::analyze_ok_la;

#[test]
fn copy_bind_is_independent_and_source_stays_live() {
    let _ = analyze_ok_la(
        r"
incipit {
    sit lista<signatus> source ← [1, 2, 3]
    varia lista<signatus> copied ← copy source
    copied.appende(4)
    nota source.longitudo()
}
",
    );
}

#[test]
fn copy_assignment_leaves_source_live() {
    let _ = analyze_ok_la(
        r"
incipit {
    sit lista<signatus> source ← own [1, 2, 3]
    varia lista<signatus> copied ← copy [4]
    copied ← source
    nota source.longitudo()
}
",
    );
}

#[test]
fn copy_parameter_entry_leaves_caller_source_live() {
    let _ = analyze_ok_la(
        r"
functio append(copy lista<signatus> xs) → vacuum {
    varia lista<signatus> local ← copy xs
    local.appende(4)
}
incipit {
    sit lista<signatus> source ← own [1, 2, 3]
    append(copy source)
    nota source.longitudo()
}
",
    );
}

#[test]
fn copy_bind_through_to_own_parameter_is_explicit() {
    let _ = analyze_ok_la(
        r"
functio take(own lista<signatus> xs) → vacuum {
    nota xs.longitudo()
}
incipit {
    sit lista<signatus> source ← [1, 2, 3]
    sit lista<signatus> copied ← copy source
    take(own copied)
    nota source.longitudo()
}
",
    );
}
