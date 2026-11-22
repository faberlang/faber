use super::{
    defines_module_inline, publish_module_items, references_module, resolve_module,
    valid_module_name,
};
use std::path::Path;

#[test]
fn module_emission_exposes_declarations_across_the_synthetic_package_boundary() {
    let source = "#![allow(dead_code)]\nfn print() {}\nconst BASE: i32 = 5;\n";
    assert_eq!(
        publish_module_items(source),
        "#![allow(dead_code)]\npub(crate) fn print() {}\npub(crate) const BASE: i32 = 5;\n"
    );
}

#[test]
fn detects_exact_crate_module_paths() {
    assert!(references_module(
        "use crate::constantia::BASE;",
        "constantia"
    ));
    assert!(references_module(
        "crate::console::print(\"x\");",
        "console"
    ));
    assert!(!references_module(
        "crate::constantian::BASE;",
        "constantia"
    ));
    assert!(!references_module("other::constantia::BASE;", "constantia"));
}

#[test]
fn detects_modules_the_emitter_already_defined_inline() {
    let code = "pub mod time {\n    pub fn now() {}\n}\nfn main() {}\n";
    assert!(defines_module_inline(code, "time"));
    assert!(!defines_module_inline(code, "consolex"));
    assert!(!defines_module_inline("mod time;\n", "time"));
}

#[test]
fn resolves_relative_siblings_and_norma_sources() -> Result<(), Box<dyn std::error::Error>> {
    let entry = Path::new("corpus/reference/keyword/importa/example.fab");
    let (name, path) =
        resolve_module(entry, "./constantia")?.ok_or("a relative sibling resolves")?;
    assert_eq!(name, "constantia");
    assert_eq!(
        path,
        Path::new("corpus/reference/keyword/importa/constantia.fab")
    );
    let (name, path) =
        resolve_module(entry, "norma:console")?.ok_or("a built-in module resolves")?;
    assert_eq!(name, "console");
    assert!(path.ends_with("lib/norma/src/console.fab"));
    Ok(())
}

#[test]
fn rejects_non_identifier_module_names() {
    assert!(valid_module_name("constantia"));
    assert!(valid_module_name("module_2"));
    assert!(!valid_module_name("2module"));
    assert!(!valid_module_name("module-name"));
}
