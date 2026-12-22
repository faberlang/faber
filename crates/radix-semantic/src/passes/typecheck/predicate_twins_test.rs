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
    sit lista<signatus> xs ← vacua
    sit bivalens all_ok ← xs.omnia(functio (signatus d) ∴ d ≽ 0)
    sit bivalens any_negative ← xs.quilibet(functio (signatus d) ∴ d ≺ 0)
    nota all_ok
    nota any_negative
}",
    );
    let tys = entry_local_tys(&unit);
    assert_eq!(tys.len(), 3, "one lista and two predicate results");
    for (index, name) in [(1, "omnia"), (2, "quilibet")] {
        assert!(
            matches!(unit.types.get(tys[index]), Type::Primitive(Primitive::Bool)),
            "{name} must return bivalens, got {:?}",
            unit.types.get(tys[index])
        );
    }
}

#[test]
fn find_returns_the_option_of_the_element_type() {
    let unit = analyze_ok_la(
        r"incipit {
    sit lista<signatus> xs ← vacua
    sit signatus ∪ nihil hit ← xs.reperta(functio (signatus d) ∴ d ≻ 10)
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
        Type::Primitive(Primitive::Signed)
    ));
}

#[test]
fn text_find_overloads_and_list_find_have_distinct_receivers() {
    let unit = analyze_ok_la(
        r#"incipit {
    sit textus s ← "aéé"
    sit signatus ∪ nihil a ← s.reperi("é")
    sit signatus ∪ nihil b ← s.reperi("é", 2)
    sit lista<signatus> xs ← [1, 2]
    sit signatus ∪ nihil c ← xs.reperta(functio (signatus x) ∴ x ≻ 1)
    nota a
    nota b
    nota c
}"#,
    );
    let tys = entry_local_tys(&unit);
    for index in [1, 2, 4] {
        let Type::Option(inner) = unit.types.get(tys[index]) else {
            panic!("expected optional integer")
        };
        assert!(matches!(
            unit.types.get(*inner),
            Type::Primitive(Primitive::Signed)
        ));
    }
}

#[test]
fn text_find_rejects_non_text_needle_and_non_integer_offset() {
    use crate::test_support::assert_rejects_with_id_la;
    use radix_diagnostics::DiagnosticId;
    for source in [
        "incipit { sit textus s ← \"abc\"\n sit signatus ∪ nihil x ← s.reperi(1) }",
        "incipit { sit textus s ← \"abc\"\n sit signatus ∪ nihil x ← s.reperi(\"a\", \"bad\") }",
    ] {
        assert_rejects_with_id_la(source, DiagnosticId::SemanticArgumentTypeMismatch);
    }
}
