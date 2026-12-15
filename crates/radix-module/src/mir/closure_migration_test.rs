//! Closure lowering regression cases.

use super::dump_source;

#[test]
fn lowers_collection_higher_order_methods_with_synthetic_closures() {
    let dump = dump_source(
        r"functio evens(lista<numerus> xs) → lista<numerus> { redde xs.filtrata(functio (numerus x) ∴ x % 2 ≡ 0) }",
    );

    assert!(dump.contains("runtime collection length"));
    assert!(dump.contains("runtime collection append"));
    assert!(dump.contains("call f1"));
    assert!(!dump.contains("collection higher-order methods before callable-value MIR lowering"));
}

#[test]
fn lowers_nested_collection_higher_order_synthetic_closures() {
    let dump = dump_source(
        r"functio counts(lista<numerus> xs) → lista<numerus> {
  redde xs.mappata(functio (numerus x) ∴ [x].filtrata(functio (numerus y) ∴ y ≽ 0).longitudo())
}",
    );

    assert!(dump.contains("function f1"));
    assert!(dump.contains("function f2"));
    assert!(dump.contains("call f2"));
    assert!(dump.contains("call f1"));
}
