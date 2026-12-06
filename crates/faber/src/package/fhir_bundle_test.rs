//! Bundle loading and source fallback through the product package seam.

use super::*;

#[cfg(feature = "hir-faber")]
#[test]
fn fhir_bundle_load_and_stale_source_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    std::fs::create_dir(root.join("src")).unwrap();
    std::fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"bundle-test\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
    )
    .unwrap();
    std::fs::write(root.join("src/main.fab"), "main { print 1 }\n").unwrap();
    let config = Config::default();
    let seams = crate::package::faber_analysis_seams();
    let bundle = radix::program::fhir::build_package_fhir(&config, root, &seams).unwrap();
    let loaded = load_package_fhir(&config, &seams, &bundle.root).unwrap();
    let direct = radix::program::analyze::analyze_package(&config, root, &seams).unwrap();
    let latin = radix::module::locale::latin_locale_pack();
    let surface = radix::module::locale::KeywordSurface::new(&latin);
    let emit = |program: &AnalyzedProgram| match radix::module::codegen::generate_from_analyzed(
        radix::module::codegen::Target::HirFaber,
        &program.nodes.values().next().unwrap().analysis,
        &surface,
    )
    .unwrap()
    {
        radix::module::Output::Faber(output) => output.code,
        _ => panic!("expected Faber output"),
    };
    assert_eq!(emit(&loaded), emit(&direct));

    let path = bundle.root.join("src/main.fab");
    let original = std::fs::read_to_string(&path).unwrap();
    let source_only = original.split("+++ sexp hir").next().unwrap();
    std::fs::write(&path, source_only).unwrap();
    let missing = load_package_fhir(&config, &seams, &bundle.root).unwrap();
    assert_eq!(emit(&missing), emit(&direct));
    std::fs::write(&path, &original).unwrap();
    let index_text = std::fs::read_to_string(&bundle.package_path).unwrap();
    let mut index: radix::program::fhir::BundleManifest = toml::from_str(&index_text).unwrap();
    index.modules[0].unit_schema_version -= 1;
    std::fs::write(&bundle.package_path, toml::to_string(&index).unwrap()).unwrap();
    let old = load_package_fhir(&config, &seams, &bundle.root).unwrap();
    assert_eq!(emit(&old), emit(&direct));
    std::fs::remove_file(&bundle.package_path).unwrap();
    let absent = load_package_fhir(&config, &seams, &bundle.root).unwrap();
    assert_eq!(emit(&absent), emit(&direct));
    std::fs::write(&bundle.package_path, "not valid toml = [").unwrap();
    let malformed = load_package_fhir(&config, &seams, &bundle.root).unwrap();
    assert_eq!(emit(&malformed), emit(&direct));
    let mut invalid: radix::program::fhir::BundleManifest = toml::from_str(&index_text).unwrap();
    invalid.identity.edition = "not-an-edition".into();
    std::fs::write(&bundle.package_path, toml::to_string(&invalid).unwrap()).unwrap();
    let invalid = load_package_fhir(&config, &seams, &bundle.root).unwrap();
    assert_eq!(emit(&invalid), emit(&direct));
    std::fs::write(&bundle.package_path, index_text).unwrap();
    let source = original.replace("print 1", "print 2");
    std::fs::write(&path, source).unwrap();
    let fallback = load_package_fhir(&config, &seams, &bundle.root).unwrap();
    let direct =
        radix::program::analyze::analyze_package_forced_source(&config, &bundle.root, &seams)
            .unwrap();
    assert_eq!(emit(&fallback), emit(&direct));
    assert_ne!(emit(&loaded), emit(&fallback));

    std::fs::remove_file(&bundle.package_path).unwrap();
    std::fs::write(&path, "main { ??? }\n").unwrap();
    assert!(load_package_fhir(&config, &seams, &bundle.root).is_err());
}
