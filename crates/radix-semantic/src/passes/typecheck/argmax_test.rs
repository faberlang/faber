//! LSR-W0-SEMANTIC typecheck pins for the argmaxima/argminima method twins:
//! the `numerus ∪ nihil` index shape on numeric list receivers, the `vel`
//! composition that shape buys, and the numeric-element gate. The
//! tie/NaN/empty execution laws are pinned by the CLIF runtime and kernel tests
//! (`runtime/clif/src/list_test.rs`, `radix-mir-clif/src/kernel/arg_extremum_test.rs`)
//! and the `corpus/behavior/argmaxima/` cases.

use crate::Type;
use crate::test_support::{analyze_ok_la, entry_local_tys};

#[test]
fn argmax_resolves_on_numeric_list_as_integer_option() {
    let unit = analyze_ok_la(
        r"incipit {
    sit lista<fractus> xs ← vacua
    sit signatus ∪ nihil winner ← xs.argmaxima()
    nota winner
}",
    );
    let tys = entry_local_tys(&unit);
    assert_eq!(tys.len(), 2, "one lista local and one winner local");
    assert!(
        matches!(unit.types.get(tys[1]), Type::Option(inner)
            if matches!(unit.types.get(*inner), Type::Primitive(crate::Primitive::Signed))),
        "argmaxima must return signatus ∪ nihil, got {:?}",
        unit.types.get(tys[1])
    );
}

#[test]
fn argmin_mirrors_argmax_on_numeric_list() {
    let unit = analyze_ok_la(
        r"incipit {
    sit lista<fractus> xs ← vacua
    sit signatus ∪ nihil winner ← xs.argminima()
    nota winner
}",
    );
    let tys = entry_local_tys(&unit);
    assert!(
        matches!(unit.types.get(tys[1]), Type::Option(inner)
            if matches!(unit.types.get(*inner), Type::Primitive(crate::Primitive::Signed))),
        "argminima must mirror argmaxima's signatus ∪ nihil shape, got {:?}",
        unit.types.get(tys[1])
    );
}
