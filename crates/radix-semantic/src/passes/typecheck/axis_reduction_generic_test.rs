//! Generic axis reductions: a copy-into destination declares one kept extent,
//! and the reduced value must unify with it across that extent's generic size
//! parameter for both `sum` and `mean` on either axis.
//!
//! Before the fix the sugar typed a single kept axis as the bare dimension
//! (`Param(C)`), which is also the whole-shape spelling, so the strict store
//! unifier rejected it against a declared `[C]` rank-one destination
//! (`SEM010:incompatible_tensor_index`). These fixtures check the accepted
//! forms and that a genuinely incompatible destination still refuses.

use crate::test_support::{assert_accepts_la, assert_rejects_with_id_la};

/// Localized copy-into fixtures: `varia` (mut) destination, Latin `summa`/`media`.
const COPY_INTO_FORMS: &str = r#"
functio sum0<magnitudo R, magnitudo C>(varia tf32[C] out, tf32[R, C] t) {
    out ⇇ t.summa(axis 0)
}
functio sum1<magnitudo R, magnitudo C>(varia tf32[R] out, tf32[R, C] t) {
    out ⇇ t.summa(axis 1)
}
functio mean0<magnitudo R, magnitudo C>(varia tf32[C] out, tf32[R, C] t) {
    out ⇇ t.mean(axis 0)
}
functio mean1<magnitudo R, magnitudo C>(varia tf32[R] out, tf32[R, C] t) {
    out ⇇ t.mean(axis 1)
}
"#;

#[test]
fn generic_copy_into_sum_and_mean_type_on_both_axes() {
    assert_accepts_la(COPY_INTO_FORMS);
}

#[test]
fn generic_copy_into_rejects_a_destination_of_the_other_kept_extent() {
    assert_rejects_with_id_la(
        r#"
functio wrong<magnitudo R, magnitudo C>(varia tf32[R] out, tf32[R, C] t) {
    out ⇇ t.summa(axis 0)
}
"#,
        radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
    );
    assert_rejects_with_id_la(
        r#"
functio wrong<magnitudo R, magnitudo C>(varia tf32[C] out, tf32[R, C] t) {
    out ⇇ t.mean(axis 1)
}
"#,
        radix_diagnostics::DiagnosticId::IncompatibleTensorIndex,
    );
}
