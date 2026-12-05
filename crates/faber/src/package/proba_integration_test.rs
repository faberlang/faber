//! End-to-end package-path tests for `.proba` discovery, filters, and import boundary.
//!
//! Drives the real `load_package_with_config` / `compile_package*` surfaces
//! (not a reimplemented mini-harness).

use super::library_resolver_from_config;
use super::test_support::{diagnostic_has_arg, diagnostic_has_id, test_temp_dir};
#[cfg(feature = "hir-rust")]
use radix::module::Output;
use radix::module::diagnostics::DiagnosticId;
use radix::module::driver::Config;
use radix::module::locale::LocalePack;
use radix::program::analyze::AnalysisSeams;
use radix::program::discovery::PackageSpec;
#[cfg(feature = "hir-rust")]
use radix::program::emit::{
    compile_package as compile_package_direct,
    compile_package_with_test_options as compile_package_with_test_options_direct,
};
use radix::program::library::LibraryResolver;
use radix::program::test_source_filter::TestSourceFilter;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

fn seams() -> AnalysisSeams {
    crate::package::faber_analysis_seams()
}

#[cfg(feature = "hir-rust")]
fn compile_with_faber_seams(config: &Config, input: &Path) -> radix::module::CompileResult {
    compile_package_direct(config, input, &crate::package::faber_emission_seams())
}

#[cfg(feature = "hir-rust")]
fn compile_with_test_options(
    config: &Config,
    input: &Path,
    selection: Option<&radix::program::frontmatter::RustTestSelection>,
    filter: Option<&TestSourceFilter>,
) -> radix::module::CompileResult {
    compile_package_with_test_options_direct(
        config,
        input,
        selection,
        filter,
        &crate::package::faber_emission_seams(),
    )
}

fn discover_package(
    input: &Path,
) -> Result<PackageSpec, Box<radix::module::diagnostics::Diagnostic>> {
    crate::package::discover_package(input)
}

fn load_with_faber_seams(
    spec: &PackageSpec,
    resolver: &LibraryResolver,
    locale_pack: Option<&LocalePack>,
    include_proba: bool,
    filter: Option<&TestSourceFilter>,
) -> Result<Vec<radix::program::PackageFile>, Vec<radix::module::diagnostics::Diagnostic>> {
    let config = locale_pack
        .cloned()
        .map(|pack| Config::default().with_resolved_locale_pack(pack))
        .unwrap_or_default();
    radix::program::analyze::load_package_with_config(
        spec,
        resolver,
        &config,
        include_proba,
        filter,
        &seams(),
    )
}

/// The structured remediation the `proba_import_forbidden` diagnostic carries.
const PROBA_IMPORT_REMEDIATION: &str = "move_shared_helpers_to_fab_module";

/// The product-default English code pack (en = authority). The loader-level
/// tests below drive `load_package_with_config` directly, so they must
/// pass the same default pack the `compile_package*`/`analyze_package` routes
/// apply — not the pack-less (registry-direct) lexing `None` would select.
fn english_pack() -> LocalePack {
    let path = radix::module::locale::workspace_locale_pack_path("en");
    LocalePack::from_toml_path(path).expect("load English locale pack")
}

fn write_minimal_lib_package(dir: &Path) {
    fs::create_dir_all(dir.join("src")).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "proba_fixture"
version = "0.1.0"
edition = "balbus"

[library]
provider = "proba_fixture"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]
"#,
    )
    .expect("manifest");
    fs::write(
        dir.join("src/helpers.fab"),
        r"@ public
fn double(int n) → int {
    return n * 2
}

@ public
fn identity(int n) → int {
    return n
}
",
    )
    .expect("helpers.fab");
}

#[test]
fn load_with_test_files_discovers_sibling_test_file_and_fab() {
    let dir = test_temp_dir("proba-discover-on");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/helpers.proba"),
        r#"import from "./helpers" helpers

fn local_helper(int n) → int {
    return helpers.double(n)
}

describe "helpers" {
    test "double via helper" {
        assert local_helper(3) ≡ 6
    }
}
"#,
    )
    .expect("helpers.proba");
    fs::write(
        dir.join("src/inline.fab"),
        r#"test "inline ok" {
    assert 1 ≡ 1
}
"#,
    )
    .expect("inline.fab");

    let spec = discover_package(dir.path()).expect("discover");
    let resolver = library_resolver_from_config(&Config::default());
    let files =
        load_with_faber_seams(&spec, &resolver, Some(&english_pack()), true, None).expect("load");
    let names: Vec<_> = files
        .iter()
        .map(|f| f.path.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert!(
        names.contains(&"helpers.fab".to_owned()),
        "product module missing: {names:?}"
    );
    assert!(
        names.contains(&"helpers.proba".to_owned()),
        "proba missing with include_proba: {names:?}"
    );
    assert!(
        names.contains(&"inline.fab".to_owned()),
        "inline fab missing: {names:?}"
    );
}

#[test]
fn load_package_selects_reader_pack_for_each_fab_and_test_file() {
    let dir = test_temp_dir("proba-per-file-locale");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/main.fab"),
        r#"main {
    print "entry"
}
"#,
    )
    .expect("main.fab");
    fs::write(
        dir.join("src/latin.fab"),
        r#"+++
locale = "la"
+++

functio salutatio() → textus {
    redde "salve"
}
"#,
    )
    .expect("latin.fab");
    fs::write(
        dir.join("src/thai.fab"),
        r#"+++
locale = "th-TH"
+++

ฟังก์ชัน ทักทาย() {
}
"#,
    )
    .expect("thai.fab");
    fs::write(
        dir.join("src/thai.proba"),
        r#"+++
locale = "th-TH"
+++

ทดสอบ "ภาษาไทย" {
    ยืนยัน จริง
}
"#,
    )
    .expect("thai.proba");

    let spec = discover_package(dir.path()).expect("discover");
    let resolver = library_resolver_from_config(&Config::default());
    let files = load_with_faber_seams(&spec, &resolver, None, true, None).expect("load");

    let pack_for = |name: &str| {
        files
            .iter()
            .find(|file| file.path.file_name().and_then(|name| name.to_str()) == Some(name))
            .and_then(|file| file.locale_pack.as_ref())
            .map(|pack| pack.metadata.id.as_str())
    };
    assert_eq!(pack_for("main.fab"), Some("en"));
    assert_eq!(pack_for("latin.fab"), Some("la"));
    assert_eq!(pack_for("thai.fab"), Some("th-TH"));
    assert_eq!(pack_for("thai.proba"), Some("th-TH"));
}

#[test]
fn load_without_test_files_skips_sibling_test_files() {
    let dir = test_temp_dir("proba-discover-off");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/helpers.proba"),
        r#"describe "x" { test "y" { assert 1 ≡ 1 } }
"#,
    )
    .expect("helpers.proba");

    let spec = discover_package(dir.path()).expect("discover");
    let resolver = library_resolver_from_config(&Config::default());
    // Production path (include_proba = false): the package loader applies the
    // product-default en code pack; pass it explicitly (a `None` pack would
    // select registry-direct lexing instead).
    let files =
        load_with_faber_seams(&spec, &resolver, Some(&english_pack()), false, None).expect("load");
    let names: Vec<_> = files
        .iter()
        .map(|f| f.path.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert!(names.contains(&"helpers.fab".to_owned()));
    assert!(
        !names.iter().any(|n| n.ends_with(".proba")),
        "production load must not include .proba: {names:?}"
    );
}

#[test]
fn single_file_test_entry_fails_closed_outside_test_path() {
    let dir = test_temp_dir("proba-entry-build");
    let proba = dir.join("solo.proba");
    fs::write(
        &proba,
        r#"test "solo" { assert 1 ≡ 1 }
"#,
    )
    .expect("solo.proba");

    let spec = PackageSpec {
        package_root: dir.path().to_path_buf(),
        source_root: dir.path().to_path_buf(),
        entry: proba.clone(),
        templates: BTreeMap::default(),
        manifest_backed: false,
        explicit_file_input: false,
        entry_import_dir: None,
    };
    let resolver = library_resolver_from_config(&Config::default());
    let Err(err) = load_with_faber_seams(&spec, &resolver, None, false, None) else {
        panic!("non-test load of .proba must fail");
    };
    assert!(
        err.iter().any(|d| {
            diagnostic_has_id(d, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(d, "issue", "proba_source_build_forbidden")
        }),
        "expected proba_source_build_forbidden, got {:?}",
        err
    );
}

#[test]
fn product_fab_cannot_import_test_file() {
    let dir = test_temp_dir("proba-import-from-fab");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/helpers.proba"),
        r#"describe "x" { test "y" { assert 1 ≡ 1 } }
"#,
    )
    .expect("helpers.proba");
    fs::write(
        dir.join("src/bad.fab"),
        r#"import from "./helpers.proba" ht
"#,
    )
    .expect("bad.fab");

    let spec = discover_package(dir.path()).expect("discover");
    let resolver = library_resolver_from_config(&Config::default());
    let Err(err) = load_with_faber_seams(&spec, &resolver, Some(&english_pack()), true, None)
    else {
        panic!("import of .proba must fail");
    };
    assert!(
        err.iter().any(|d| {
            diagnostic_has_id(d, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(d, "issue", "proba_import_forbidden")
        }),
        "expected proba_import_forbidden: {:?}",
        err
    );
    assert!(
        err.iter()
            .any(|d| diagnostic_has_arg(d, "remediation", PROBA_IMPORT_REMEDIATION)),
        "expected required remediation, got {:?}",
        err
    );
}

#[test]
fn test_file_cannot_import_another_test_file() {
    let dir = test_temp_dir("proba-import-proba");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/a.proba"),
        r#"fn shared() → int { return 1 }
describe "a" { test "ok" { assert 1 ≡ 1 } }
"#,
    )
    .expect("a.proba");
    fs::write(
        dir.join("src/b.proba"),
        r#"import from "./a.proba" a
describe "b" { test "use a" { assert a.shared() ≡ 1 } }
"#,
    )
    .expect("b.proba");

    let spec = discover_package(dir.path()).expect("discover");
    let resolver = library_resolver_from_config(&Config::default());
    let Err(err) = load_with_faber_seams(&spec, &resolver, Some(&english_pack()), true, None)
    else {
        panic!("proba→proba import must fail");
    };
    assert!(
        err.iter().any(|d| {
            diagnostic_has_id(d, DiagnosticId::PackageBuildFailed)
                && diagnostic_has_arg(d, "issue", "proba_import_forbidden")
                && diagnostic_has_arg(d, "remediation", PROBA_IMPORT_REMEDIATION)
        }),
        "expected proba_import_forbidden with required remediation: {:?}",
        err
    );
}

#[test]
fn test_file_may_import_product_fab_helpers() {
    let dir = test_temp_dir("proba-import-fab");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/helpers.proba"),
        r#"import from "./helpers" helpers

describe "helpers" {
    test "double works" {
        assert helpers.double(4) ≡ 8
    }
}
"#,
    )
    .expect("helpers.proba");

    let spec = discover_package(dir.path()).expect("discover");
    let resolver = library_resolver_from_config(&Config::default());
    let files =
        load_with_faber_seams(&spec, &resolver, Some(&english_pack()), true, None).expect("load");
    assert!(
        files
            .iter()
            .any(|f| f.path.file_name().and_then(|n| n.to_str()) == Some("helpers.proba")),
        "expected helpers.proba loaded"
    );
    assert!(
        files
            .iter()
            .any(|f| f.path.file_name().and_then(|n| n.to_str()) == Some("helpers.fab")),
        "expected product helpers.fab pulled via import edge"
    );
}

#[test]
fn test_file_filter_include_selects_only_matching_test_file() {
    let dir = test_temp_dir("proba-filter-include");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/math.proba"),
        r#"describe "math" { test "ok" { assert 1 ≡ 1 } }
"#,
    )
    .expect("math.proba");
    fs::write(
        dir.join("src/scene.proba"),
        r#"describe "scene" { test "ok" { assert 1 ≡ 1 } }
"#,
    )
    .expect("scene.proba");

    let filter = TestSourceFilter {
        include: vec!["math.proba".to_owned()],
        exclude: vec![],
    };
    let spec = discover_package(dir.path()).expect("discover");
    let resolver = library_resolver_from_config(&Config::default());
    let files = load_with_faber_seams(&spec, &resolver, None, true, Some(&filter)).expect("load");
    let proba_names: Vec<_> = files
        .iter()
        .filter_map(|f| {
            let name = f.path.file_name()?.to_str()?;
            name.ends_with(".proba").then(|| name.to_owned())
        })
        .collect();
    assert_eq!(proba_names, vec!["math.proba".to_owned()]);
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_build_path_ignores_adjacent_test_file() {
    let dir = test_temp_dir("proba-build-ignore");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/helpers.proba"),
        r"// this would not even parse as product — intentionally invalid if loaded
this is not valid faber
",
    )
    .expect("helpers.proba");

    let result = compile_with_faber_seams(&Config::default(), dir.path());
    assert!(
        result.success(),
        "build must ignore invalid adjacent .proba: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn compile_test_path_includes_test_files_with_helpers() {
    let dir = test_temp_dir("proba-compile-test");
    write_minimal_lib_package(dir.path());
    fs::write(
        dir.join("src/helpers.proba"),
        r#"import from "./helpers" helpers

fn triple(int n) → int {
    return helpers.double(n) + n
}

describe "helpers" {
    test "triple via helpers" {
        assert triple(3) ≡ 9
    }
}
"#,
    )
    .expect("helpers.proba");
    fs::write(
        dir.join("src/inline.fab"),
        r#"test "inline still works" {
    assert 2 ≡ 2
}
"#,
    )
    .expect("inline.fab");

    let result = compile_with_test_options(&Config::default(), dir.path(), None, None);
    assert!(
        result.success(),
        "test compile failed: {:?}",
        result.diagnostics
    );
    let Some(Output::Rust(output)) = result.output else {
        panic!("expected rust output");
    };
    assert!(
        output.code.contains("helpers_proba") || output.code.contains("#[test]"),
        "expected proba harness emission:\n{}",
        output.code
    );
}

#[test]
fn norma_src_test_sections_are_discovered_beside_product_sources() {
    let norma_src = radix::program::library_home()
        .expect("library home resolves in-tree")
        .join("norma/src");
    assert!(
        norma_src.is_dir(),
        "expected in-tree lib/norma/src at {}",
        norma_src.display()
    );
    // The 2026-11-04 migration moved the former math.proba cases into the
    // colocated math.fab `+++ faber test` section.
    let math_fab = norma_src.join("math.fab");
    assert!(
        math_fab.is_file(),
        "stdlib test-section fixture missing: {}",
        math_fab.display()
    );
    let source = fs::read_to_string(&math_fab).expect("read math.fab");
    assert!(
        source.contains("+++ faber test"),
        "math.fab must retain its colocated Faber test section"
    );

    let files =
        radix::program::source_files::package_source_files(&norma_src, true).expect("discover");
    assert!(
        files.iter().any(|path| path.ends_with("math.fab")),
        "test-source discovery must find the combined product/test source"
    );
    let prod = radix::program::source_files::package_source_files(&norma_src, false).expect("prod");
    assert!(
        !prod.iter().any(|path| path.ends_with(".proba")),
        "production discovery must skip legacy *.proba files under norma/src"
    );
}

#[cfg(feature = "hir-rust")]
#[test]
fn norma_style_test_file_loads_with_local_product_import() {
    // Mirrors norma/src layout: product .fab + colocated .proba importing it.
    // Norma itself has no faber.toml; prove the package test path for that shape.
    let dir = test_temp_dir("norma-style-proba");
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("src");
    fs::write(
        dir.join("faber.toml"),
        r#"[package]
name = "norma_style"
version = "0.1.0"
edition = "balbus"

[library]
provider = "norma_style"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["rust"]
"#,
    )
    .expect("manifest");
    // Slim pure surface matching mathesis-style catalog helpers.
    fs::write(
        src.join("mathesis.fab"),
        r"@ public
fn PI() → float {
    return 3.141592653589793
}

@ public
fn addita(float a, float b) → float {
    return a + b
}
",
    )
    .expect("mathesis.fab");
    // En-surface fixture mirroring the norma mathesis catalog style (import +
    // describe/test blocks). The real `norma/src/mathesis.proba` is Latin
    // surface with its own `privata` import; pinning the probe here keeps the
    // package test independent of the sibling repo's surface.
    let proba_body = r#"import from "./mathesis" mathesis

fn sum_pi(float x) → float {
    return mathesis.addita(mathesis.PI(), x)
}

describe "mathesis catalog" {
    test "PI is positive" {
        assert mathesis.PI() ≻ 0.0
    }

    test "addita composes with PI helper" {
        assert sum_pi(0.0) ≡ mathesis.PI()
    }
}
"#
    .to_owned();
    fs::write(src.join("mathesis.proba"), proba_body).expect("mathesis.proba");

    let result = compile_with_test_options(&Config::default(), dir.path(), None, None);
    assert!(
        result.success(),
        "norma-style proba compile failed: {:?}",
        result.diagnostics
    );
}
