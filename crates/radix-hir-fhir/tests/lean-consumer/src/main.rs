#[cfg(not(feature = "private-tests"))]
fn main() {}

#[cfg(feature = "private-tests")]
fn main() {
    let unit = radix_hir_fhir::loaded::load_sexp(include_str!("../unit.fhir")).expect("load HIR");
    assert!(unit.artifact.hir.entry.is_some());
    assert!(
        unit.interner.lookup("Salve, Munde!").is_some(),
        "expected string literal in reconstructed interner"
    );
    println!("loaded {} HIR item(s)", unit.artifact.hir.items.len());
}
