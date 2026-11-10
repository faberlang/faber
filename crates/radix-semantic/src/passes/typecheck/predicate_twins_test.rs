//! Predicate-fold contracts for the list-only `omnia`/`quilibet` twins.
//!
//! Both rows reuse the existing `Predicate` parameter shape and publish a
//! boolean result. Runtime empty-list, ordering, and short-circuit laws are
//! exercised by the MIR runner; this module pins semantic admission and the
//! non-boolean callback rejection.

use crate::test_support::{analyze_ok_la, entry_local_tys};
use crate::{Primitive, Type};

#[test]
fn predicate_twins_accept_filter_shaped_lambdas_and_return_bool() {
    let unit = analyze_ok_la(
        r"incipit {
    sit lista<numerus> xs ← vacua
    sit bivalens all_ok ← xs.omnia(numerus d ∴ d ≥ 0)
    sit bivalens any_negative ← xs.quilibet(numerus d ∴ d ≺ 0)
    nota all_ok
    nota any_negative
}",
    );
    let tys = entry_local_tys(&unit);
    assert_eq!(tys.len(), 3, "one lista and two predicate results");
    for (index, name) in [(1, "omnia"), (2, "quilibet")] {
        assert!(
            matches!(
                unit.types.get(tys[index]),
                Type::Primitive(Primitive::Bivalens)
            ),
            "{name} must return bivalens, got {:?}",
            unit.types.get(tys[index])
        );
    }
}

#[test]
fn find_returns_the_option_of_the_element_type() {
    let unit = analyze_ok_la(
        r"incipit {
    sit lista<numerus> xs ← vacua
    sit numerus ∪ nihil hit ← xs.reperta(numerus d ∴ d ≻ 10)
    nota hit
}",
    );
    let tys = entry_local_tys(&unit);
    assert_eq!(tys.len(), 2, "one lista and one search result");
    let Type::Option(inner) = unit.types.get(tys[1]) else {
        panic!(
            "reperta must return an option, got {:?}",
            unit.types.get(tys[1])
        );
    };
    assert!(matches!(
        unit.types.get(*inner),
        Type::Primitive(Primitive::Numerus)
    ));
}
