use radix_codegen_shared::Codegen;

fn main() {
    let unit = radix_hir_fhir::loaded::load_sexp(include_str!("../unit.fhir")).expect("load HIR");
    let mut emitter = radix_hir_ts::TsCodegen::new(&unit.artifact.hir, &unit.types, &unit.interner);
    emitter.set_failable_facts(&unit.failable_facts);
    emitter.set_library_registry(&unit.artifact.libraries);
    let output = emitter.generate(&unit.artifact.hir, &unit.types, &unit.interner).expect("emit TypeScript");
    assert!(output.code.contains(r#"console.log("Salve, Munde!")"#));
    assert!(!output.code.contains("no entry function"));
    println!("{}", output.code);
}
