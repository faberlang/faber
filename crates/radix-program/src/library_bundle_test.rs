//! Consumer-level tests for admitting installed library bundle units.
use super::*;
use crate::analyze::analyze_package_retaining_library_cache;
use radix_module::driver::Config;
use std::fs;
use std::path::Path;

fn consumer_analysis(config: &Config, entry: &Path) -> (u64, String) {
    let (program, mut cache) = analyze_package_retaining_library_cache(
        config,
        entry,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("consumer analysis");
    let import = program
        .entry_node()
        .unwrap()
        .expanded_library_imports
        .iter()
        .find(|import| import.module.package == "prov")
        .unwrap();
    let resolver = LibraryResolver::new(config.library_home.as_ref().unwrap());
    let analysis = library_cached_analysis(import, &resolver, &mut cache).unwrap();
    let latin = radix_module::locale::latin_locale_pack();
    let surface = radix_module::locale::KeywordSurface::new(&latin);
    let output = radix_module::codegen::generate_from_analyzed(
        radix_module::codegen::Target::HirFaber,
        analysis,
        &surface,
    )
    .unwrap();
    let radix_module::Output::Faber(output) = output else {
        panic!("Faber output")
    };
    (analysis.analysis_stamp.get(), output.code)
}

#[test]
fn consumer_admits_matching_bundle_and_falls_back_for_unusable_cache() {
    let dir = crate::test_support::test_temp_dir("library-bundle-consumer");
    let home = dir.join("home");
    let provider = home.join("prov");
    fs::create_dir_all(provider.join("src")).unwrap();
    fs::write(provider.join("faber.toml"), "[package]\nname = \"prov\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"prov\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n").unwrap();
    fs::write(
        provider.join("src/math.fab"),
        "@ public\nfn one() → i32 { return 1 }\n@ kernel relaxed\n@ public\nfn loose(f32 x) → f32 { return x + 1.0 }\n",
    )
    .unwrap();
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "import from \"prov:math\" math\nmain { print math.one() }\n",
    )
    .unwrap();
    let config = Config::default().with_library_home(home.clone());
    let (stamp, direct) = consumer_analysis(&config, &entry);
    assert_ne!(stamp, 0, "direct source analysis");
    let budget_config = config.clone().with_complexity_budget(0);
    let (stamp, budget_direct) = consumer_analysis(&budget_config, &entry);
    assert_ne!(stamp, 0, "non-default policy analyzes authored source");
    let safe_config = config.clone().with_safe_kernels();
    let (_, safe_direct) = consumer_analysis(&safe_config, &entry);
    assert_ne!(
        direct, safe_direct,
        "kernel policy changes the analyzed provider"
    );
    let bundle = crate::fhir::build_package_fhir(
        &config
            .clone()
            .with_target(radix_module::codegen::Target::HirFhir),
        &provider,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("build bundle");
    let installed = home.join("installed");
    fs::rename(&bundle.root, &installed).unwrap();
    fs::remove_dir_all(&provider).unwrap();
    fs::rename(&installed, &provider).unwrap();
    let (stamp, bundled) = consumer_analysis(&config, &entry);
    assert_eq!(stamp, 0, "bundle HIR admitted");
    assert_eq!(direct, bundled, "library emission parity");
    let (stamp, budget_bundled) = consumer_analysis(&budget_config, &entry);
    assert_ne!(
        stamp, 0,
        "non-default consumer policy must not admit bundle HIR"
    );
    assert_eq!(budget_direct, budget_bundled, "non-default policy parity");
    let (stamp, safe_bundled) = consumer_analysis(&safe_config, &entry);
    assert_ne!(stamp, 0, "kernel policy requires source analysis");
    assert_eq!(safe_direct, safe_bundled, "kernel policy parity");
    let manifest_path = provider.join("faber.toml");
    let manifest = fs::read_to_string(&manifest_path).unwrap();
    fs::write(
        &manifest_path,
        format!("{manifest}\n# changed reader context\n"),
    )
    .unwrap();
    assert_ne!(
        consumer_analysis(&config, &entry).0,
        0,
        "changed manifest is not certified"
    );
    fs::write(&manifest_path, manifest).unwrap();
    let app = dir.join("app");
    fs::create_dir_all(app.join("src")).unwrap();
    fs::write(app.join("faber.toml"), "[package]\nname = \"app\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[dependencies]\nprov = \"1.0.0\"\n").unwrap();
    let locked_root = provider.display();
    fs::write(app.join("faber.lock"), format!("[[package]]\nname = \"prov\"\nversion = \"1.0.0\"\nsource = \"path:{locked_root}\"\npackage_root = \"{locked_root}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{locked_root}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n")).unwrap();
    let locked_entry = app.join("src/main.fab");
    fs::copy(&entry, &locked_entry).unwrap();
    let (stamp, locked) = consumer_analysis(&config, &locked_entry);
    assert_eq!(stamp, 0, "locked bundle HIR admitted");
    assert_eq!(direct, locked, "locked library emission parity");

    let document = provider.join("src/math.fab");
    let text = fs::read_to_string(&document).unwrap();
    fs::write(&document, text.replace("return 1", "return 2")).unwrap();
    let (stamp, changed) = consumer_analysis(&config, &entry);
    assert_ne!(stamp, 0, "stale source reanalyzed");
    assert_ne!(direct, changed, "edited provider was used");
    fs::write(&document, &text).unwrap();
    let split = radix_module::driver::split_frontmatter(&text).unwrap();
    let marker_line = split.hir_section().unwrap().line;
    let prefix: String = text.split_inclusive('\n').take(marker_line - 1).collect();
    fs::write(&document, prefix).unwrap();
    assert_ne!(
        consumer_analysis(&config, &entry).0,
        0,
        "missing HIR reanalyzed"
    );
    fs::write(&document, &text).unwrap();
    let index_path = provider.join(crate::fhir::BUNDLE_MANIFEST_FILE);
    let index_text = fs::read_to_string(&index_path).unwrap();
    let mut index: crate::fhir::BundleManifest = toml::from_str(&index_text).unwrap();
    index.modules[0].unit_schema_version -= 1;
    fs::write(&index_path, toml::to_string(&index).unwrap()).unwrap();
    assert_ne!(
        consumer_analysis(&config, &entry).0,
        0,
        "old schema reanalyzed"
    );
    fs::write(&index_path, "not toml = [").unwrap();
    assert_ne!(
        consumer_analysis(&config, &entry).0,
        0,
        "invalid index reanalyzed"
    );
    fs::remove_file(&index_path).unwrap();
    assert_ne!(
        consumer_analysis(&config, &entry).0,
        0,
        "missing index reanalyzed"
    );
}

#[test]
fn imported_bundle_unit_rechecks_external_interface() {
    let dir = crate::test_support::test_temp_dir("library-bundle-external");
    let home = dir.join("home");
    for provider in ["prov", "ext"] {
        let root = home.join(provider);
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(root.join("faber.toml"), format!("[package]\nname = \"{provider}\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"{provider}\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n")).unwrap();
    }
    fs::write(
        home.join("ext/src/base.fab"),
        "@ public\nfn value() → i32 { return 1 }\n",
    )
    .unwrap();
    let provider = home.join("prov");
    fs::write(
        provider.join("src/math.fab"),
        "import from \"ext:base\" * as base\n@ public\nfn one() → i32 { return base.value() }\n",
    )
    .unwrap();
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "import from \"prov:math\" math\nmain { print math.one() }\n",
    )
    .unwrap();
    let config = Config::default().with_library_home(home.clone());
    let (_, direct) = consumer_analysis(&config, &entry);
    let bundle = crate::fhir::build_package_fhir(
        &config
            .clone()
            .with_target(radix_module::codegen::Target::HirFhir),
        &provider,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("build bundle");
    let installed = home.join("installed");
    fs::rename(&bundle.root, &installed).unwrap();
    fs::remove_dir_all(&provider).unwrap();
    fs::rename(&installed, &provider).unwrap();
    let (stamp, bundled) = consumer_analysis(&config, &entry);
    assert_eq!(stamp, 0, "matching dependency contract admits the unit");
    assert_eq!(direct, bundled);
    fs::write(
        home.join("ext/src/base.fab"),
        "@ public\nfn value() → i32 { return 1 }\n@ public\nfn extra() → i32 { return 2 }\n",
    )
    .unwrap();
    assert!(
        crate::fhir::load_bundle(&provider).is_ok(),
        "bundle loader does not check external dependencies"
    );
    let (stamp, _) = consumer_analysis(&config, &entry);
    assert_ne!(
        stamp, 0,
        "changed external interface requires source analysis"
    );
}
