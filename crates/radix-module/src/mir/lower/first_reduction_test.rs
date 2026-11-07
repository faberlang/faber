//! Runner behavior pins for `reducta via prima` (en `reduce via first`) over
//! tensor and matrix sources, through the reduction fold seam.
//!
//! The run-side contract rows (total evaluation, `nihil` for no-match and
//! empty sources, row-major selection, predicate-error propagation) live in
//! corpus/behavior/first-reduction/; what stays here is the compile-time
//! verdict the corpus lane of this batch does not carry.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, RunSourceError, run_source};

#[test]
fn first_is_optional_even_over_a_statically_non_empty_source() {
    // No element need satisfy the predicate, so the result is `T ∪ nihil`
    // regardless of the source extent: binding it to a plain `fractus` is a
    // type error.
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript)
            .with_dev_locale_root(),
    );
    let mut host = BufferHost::default();
    let result = run_source(
        &session,
        "first_plain.fab",
        r"functio elige(tf32[2] x) → fractus {
    redde reducta via prima ex x sit v { redde v ≻ 5.0 }
}
incipit { }",
        &mut host,
    );
    assert!(
        matches!(result, Err(RunSourceError::Frontend(_))),
        "a first reduction into a non-optional result must not check: {result:?}"
    );
}
