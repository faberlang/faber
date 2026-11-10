//! BB-8R pins: shared ops, prefix equality, and overflow alternate exit
//! across `lista<T, magnitudo N>`, `textus<N>`, `ascii<N>`, and `octeti<N>`.

use super::test_support::{assert_accepts_la, assert_rejects_with_issue_la};

const FAILABLE_ISSUE: &str = "failable_call_requires_handler";

#[cfg(feature = "hir-rust")]
#[test]
fn bounded_ops_get_and_slice_typecheck() {
    // need Q3 (operator 2026-10-17): list `sectio` (slice) reports
    // on the error channel the way `at` does, so a helper calling it needs
    // `⇥ textus`; text/ascii `sectio` keep trimming and need no handler.
    assert_accepts_la(
        r"functio probe(
    lista<numerus, magnitudo 8> xs,
    textus<magnitudo 8> t,
    ascii<magnitudo 8> a,
    lista<b8, magnitudo 8> o
) → vacuum ⇥ textus {
    sit numerus ∪ nihil got ← xs.accipe(0)
    sit lista<numerus> slice ← xs.sectio(0, 2)
    nota got
    nota slice
    nota t.accipe(0)
    nota t.sectio(0, 2)
    nota a.accipe(0)
    nota a.sectio(0, 2)
    nota o.accipe(0)
    nota o.sectio(0, 2)
}

incipit {
    nota 0
}",
    );
    // The ruling's SEM011 pin: the same list `sectio` in a helper without
    // an error channel is rejected.
    assert_rejects_with_issue_la(
        r"functio probe(lista<numerus, magnitudo 8> xs) → vacuum {
    nota xs.sectio(0, 2)
}

incipit {
    nota 0
}",
        FAILABLE_ISSUE,
    );
}

#[test]
fn bounded_ops_do_not_invent_capacitas() {
    // Unknown methods on intrinsic receivers infer rather than error. The pin
    // is that `capacitas` is not a registered op on any family in this unit.
    assert!(radix_intrinsics::lookup_method(radix_intrinsics::IntrinsicReceiver::Lista, "capacitas", 0).is_none());
    assert!(radix_intrinsics::lookup_method(radix_intrinsics::IntrinsicReceiver::Textus, "capacitas", 0).is_none());
    assert!(radix_intrinsics::lookup_method(radix_intrinsics::IntrinsicReceiver::Ascii, "capacitas", 0).is_none());
}
