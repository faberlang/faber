//! Resolution of bundled modules does not require an extracted source tree.

use radix_program::library::LibraryResolver;
use radix_program::stdlib_bundle::{
    StdlibBundle, StdlibModule, embedded_norma_module, set_stdlib_bundle,
};
use std::collections::BTreeMap;

#[test]
fn bundled_norma_resolves_both_spellings_and_relative_imports_without_files() {
    let module = |source: &str| StdlibModule {
        source: source.to_owned(),
        #[cfg(feature = "hir-fhir")]
        hir_zstd: None,
    };
    let bundle = Box::leak(Box::new(StdlibBundle {
        modules: BTreeMap::from([
            ("console".to_owned(), module("console source")),
            ("nested/json".to_owned(), module("json source")),
        ]),
        locales: BTreeMap::new(),
    }));
    set_stdlib_bundle(bundle);
    let resolver = LibraryResolver::with_optional_home(None);
    let console = resolver
        .resolve("faber:console")
        .expect("resolve")
        .expect("module");
    let json = resolver
        .resolve("norma:nested/json")
        .expect("resolve")
        .expect("module");
    assert_eq!(console.package, "norma");
    assert_eq!(
        embedded_norma_module(&console.interface_path)
            .expect("source")
            .source,
        "console source"
    );
    assert_eq!(
        resolver
            .resolve_from_library(&json, "../console")
            .expect("relative")
            .expect("module")
            .interface_path,
        console.interface_path
    );
    assert!(
        resolver
            .resolve_from_library(&json, "../../outside")
            .is_err()
    );
    assert!(resolver.resolve("norma:missing").is_err());
}

#[test]
fn explicit_norma_checkout_shadows_bundle() {
    let root = tempfile::tempdir().expect("temporary home");
    let src = root.path().join("norma/src");
    std::fs::create_dir_all(&src).expect("source directory");
    std::fs::write(src.join("console.fab"), "checkout").expect("source");
    let resolver = LibraryResolver::new(root.path());
    let module = resolver
        .resolve("norma:console")
        .expect("resolve")
        .expect("module");
    assert_eq!(module.interface_path, src.join("console.fab"));
    assert!(embedded_norma_module(&module.interface_path).is_none());
    assert!(resolver.resolve("norma:nested/json").is_err());
}
