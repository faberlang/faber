//! Consumer-level tests for admitting installed library bundle units.
use crate::analyze::analyze_package_retaining_library_cache;
use crate::library::*;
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
    let (stamp, unindexed) = consumer_analysis(&config, &entry);
    assert_eq!(stamp, 0, "a fresh section is admitted without its index");
    assert_eq!(direct, unindexed, "unindexed section parity");
    let prefix: String = text.split_inclusive('\n').take(marker_line - 1).collect();
    fs::write(&document, prefix).unwrap();
    assert_ne!(
        consumer_analysis(&config, &entry).0,
        0,
        "missing index and HIR reanalyzed"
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

const PROV_MANIFEST: &str = "[package]\nname = \"prov\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"prov\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\ntargets = [\"fhir\"]\n";

fn build_provider_bundle(config: &Config, provider: &Path) -> crate::fhir::PackageFhir {
    crate::fhir::build_package_fhir(
        &config
            .clone()
            .with_target(radix_module::codegen::Target::HirFhir),
        provider,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("build bundle")
}

/// Copy the bundled document over its authored source and drop the bundle root, so the
/// authored tree carries a `+++ sexp hir` section with no `faber-hir.toml` anywhere above it.
fn splice_section_into_source(bundle: &crate::fhir::PackageFhir, document: &Path, relative: &str) {
    fs::copy(bundle.root.join(relative), document).unwrap();
    fs::remove_dir_all(&bundle.root).unwrap();
}

/// Rewrite the document's `+++ sexp hir` marker line without its freshness stamp.
fn unstamped(document: &str) -> String {
    let line = radix_module::driver::split_frontmatter(document)
        .unwrap()
        .hir_section()
        .unwrap()
        .line;
    document
        .split_inclusive('\n')
        .enumerate()
        .map(|(index, text)| {
            if index + 1 == line {
                "+++ sexp hir\n"
            } else {
                text
            }
        })
        .collect()
}

#[test]
fn unindexed_section_is_admitted_when_fresh_and_falls_back_otherwise() {
    let dir = crate::test_support::test_temp_dir("library-section-consumer");
    let home = dir.join("home");
    let provider = home.join("prov");
    fs::create_dir_all(provider.join("src")).unwrap();
    fs::write(provider.join("faber.toml"), PROV_MANIFEST).unwrap();
    fs::write(
        provider.join("src/math.fab"),
        "@ public\nfn one() → i32 { return 1 }\n",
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
    let document = provider.join("src/math.fab");
    splice_section_into_source(
        &build_provider_bundle(&config, &provider),
        &document,
        "src/math.fab",
    );
    let text = fs::read_to_string(&document).unwrap();
    let (stamp, sectioned) = consumer_analysis(&config, &entry);
    assert_eq!(stamp, 0, "fresh section admitted without an index");
    assert_eq!(direct, sectioned, "section emission parity");

    fs::write(&document, text.replace("return 1", "return 2")).unwrap();
    let (stamp, edited) = consumer_analysis(&config, &entry);
    assert_ne!(stamp, 0, "stale section reanalyzed");
    assert_ne!(direct, edited, "edited provider was used");
    fs::write(&document, &text).unwrap();

    let manifest_path = provider.join("faber.toml");
    let manifest = fs::read_to_string(&manifest_path).unwrap();
    fs::write(
        &manifest_path,
        format!("{manifest}# changed reader context\n"),
    )
    .unwrap();
    let (stamp, uncertified) = consumer_analysis(&config, &entry);
    assert_ne!(stamp, 0, "changed manifest is not certified");
    assert_eq!(direct, uncertified, "policy mismatch falls back to source");
    fs::write(&manifest_path, manifest).unwrap();

    let split = radix_module::driver::split_frontmatter(&text).unwrap();
    let section = split.hir_section().unwrap();
    let start = section.byte_offset as usize;
    let mut malformed = text.clone();
    malformed.replace_range(start..start + 9, "not-sexp!!");
    fs::write(&document, &malformed).unwrap();
    let (stamp, undecodable) = consumer_analysis(&config, &entry);
    assert_ne!(stamp, 0, "malformed section reanalyzed");
    assert_eq!(
        direct, undecodable,
        "malformed section falls back to source"
    );
    let unstamped_text = unstamped(&text);
    fs::write(&document, &unstamped_text).unwrap();
    let (stamp, unstamped_hit) = consumer_analysis(&config, &entry);
    assert_eq!(stamp, 0, "unstamped section without imports admitted");
    assert_eq!(direct, unstamped_hit, "unstamped section parity");

    fs::write(&document, unstamped_text.replace("return 1", "return 2")).unwrap();
    let (stamp, unstamped_edited) = consumer_analysis(&config, &entry);
    assert_ne!(stamp, 0, "edited unstamped section reanalyzed");

    fs::write(&document, "@ public\nfn one() → i32 { return 2 }\n").unwrap();
    let (stamp, edited_control) = consumer_analysis(&config, &entry);
    assert_ne!(stamp, 0, "edited source control");
    assert_eq!(
        edited_control, unstamped_edited,
        "edited unstamped section falls back to edited source"
    );

    fs::write(
        &document,
        format!("{unstamped_text}\n+++ faber test\nmain {{}}\n"),
    )
    .unwrap();
    let (stamp, trailing_section) = consumer_analysis(&config, &entry);
    assert_ne!(
        stamp, 0,
        "unstamped section with trailing section reanalyzed"
    );
    assert_eq!(
        direct, trailing_section,
        "trailing section falls back to source"
    );

    let rewrite_unstamped_identity = |mutate: fn(&mut radix_hir_fhir::SourceIdentity)| {
        let mut artifact = radix_hir_fhir::decode_sexp(section.content).unwrap();
        mutate(&mut artifact.source_identity);
        let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
        radix_module::driver::splice_hir_cache_section(&unstamped_text, None, &payload).unwrap()
    };

    fs::write(
        &document,
        rewrite_unstamped_identity(|identity| identity.content_hash.clear()),
    )
    .unwrap();
    let (stamp, missing_hash) = consumer_analysis(&config, &entry);
    assert_ne!(stamp, 0, "unstamped section without source hash reanalyzed");
    assert_eq!(direct, missing_hash, "missing hash falls back to source");

    fs::write(
        &document,
        rewrite_unstamped_identity(|identity| identity.relative_path.clear()),
    )
    .unwrap();
    let (stamp, missing_path) = consumer_analysis(&config, &entry);
    assert_ne!(
        stamp, 0,
        "unstamped section without relative path reanalyzed"
    );
    assert_eq!(
        direct, missing_path,
        "missing relative path falls back to source"
    );

    fs::write(
        &document,
        rewrite_unstamped_identity(|identity| identity.relative_path = "src/other.fab".to_owned()),
    )
    .unwrap();
    let (stamp, wrong_path) = consumer_analysis(&config, &entry);
    assert_ne!(
        stamp, 0,
        "unstamped section with mismatched relative path reanalyzed"
    );
    assert_eq!(
        direct, wrong_path,
        "mismatched relative path falls back to source"
    );
}

#[test]
fn unindexed_importing_section_needs_its_stamp_and_rechecks_external_interface() {
    let dir = crate::test_support::test_temp_dir("library-section-external");
    let home = dir.join("home");
    for provider in ["prov", "ext"] {
        let root = home.join(provider);
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("faber.toml"),
            PROV_MANIFEST
                .replace("\"prov\"", &format!("\"{provider}\""))
                .replace("provider = \"prov\"", &format!("provider = \"{provider}\"")),
        )
        .unwrap();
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
    let (stamp, direct) = consumer_analysis(&config, &entry);
    assert_ne!(stamp, 0, "direct source analysis");
    let document = provider.join("src/math.fab");
    splice_section_into_source(
        &build_provider_bundle(&config, &provider),
        &document,
        "src/math.fab",
    );
    let text = fs::read_to_string(&document).unwrap();
    let (stamp, sectioned) = consumer_analysis(&config, &entry);
    assert_eq!(
        stamp, 0,
        "stamped importing section admitted without an index"
    );
    assert_eq!(direct, sectioned, "section emission parity");
    fs::write(&document, unstamped(&text)).unwrap();
    let (stamp, unstamped) = consumer_analysis(&config, &entry);
    assert_ne!(
        stamp, 0,
        "an unstamped importing section needs source analysis"
    );
    assert_eq!(direct, unstamped, "unstamped section falls back to source");
    fs::write(&document, &text).unwrap();
    fs::write(
        home.join("ext/src/base.fab"),
        "@ public\nfn value() → i32 { return 1 }\n@ public\nfn extra() → i32 { return 2 }\n",
    )
    .unwrap();
    let (stamp, _) = consumer_analysis(&config, &entry);
    assert_ne!(
        stamp, 0,
        "changed external interface requires source analysis"
    );
}

#[test]
fn unindexed_section_without_a_package_manifest_falls_back_to_source() {
    let dir = crate::test_support::test_temp_dir("library-section-manifestless");
    let home = dir.join("home");
    let provider = home.join("prov");
    fs::create_dir_all(provider.join("src")).unwrap();
    fs::write(provider.join("faber.toml"), PROV_MANIFEST).unwrap();
    fs::write(
        provider.join("src/math.fab"),
        "@ public\nfn one() → i32 { return 1 }\n",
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
    let bundle = build_provider_bundle(&config, &provider);
    let loose = dir.join("loose");
    fs::create_dir_all(&loose).unwrap();
    fs::copy(bundle.root.join("src/math.fab"), loose.join("math.fab")).unwrap();
    let app = dir.join("app");
    fs::create_dir_all(app.join("src")).unwrap();
    fs::write(app.join("faber.toml"), "[package]\nname = \"app\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[dependencies]\nprov = \"1.0.0\"\n").unwrap();
    let locked_root = provider.display();
    let interface_root = loose.display();
    fs::write(app.join("faber.lock"), format!("[[package]]\nname = \"prov\"\nversion = \"1.0.0\"\nsource = \"path:{locked_root}\"\npackage_root = \"{locked_root}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{interface_root}\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n")).unwrap();
    let locked_entry = app.join("src/main.fab");
    fs::copy(&entry, &locked_entry).unwrap();
    let (stamp, unlocked) = consumer_analysis(&config, &locked_entry);
    assert_ne!(
        stamp, 0,
        "no package manifest above the section certifies its policy"
    );
    assert_eq!(direct, unlocked, "uncertified section falls back to source");
}

#[test]
fn bundle_is_loaded_once_for_every_module_of_one_root() {
    let dir = crate::test_support::test_temp_dir("library-bundle-single-load");
    let home = dir.join("home");
    let provider = home.join("prov");
    fs::create_dir_all(provider.join("src")).unwrap();
    fs::write(provider.join("faber.toml"), PROV_MANIFEST).unwrap();
    fs::write(
        provider.join("src/math.fab"),
        "@ public\nfn one() → i32 { return 1 }\n",
    )
    .unwrap();
    fs::write(
        provider.join("src/logic.fab"),
        "@ public\nfn yes() → bool { return true }\n",
    )
    .unwrap();
    let entry = dir.join("main.fab");
    fs::write(
        &entry,
        "import from \"prov:math\" math\nimport from \"prov:logic\" logic\nmain {\n  print math.one()\n  print logic.yes()\n}\n",
    )
    .unwrap();
    let config = Config::default().with_library_home(home.clone());
    let bundle = build_provider_bundle(&config, &provider);
    let installed = home.join("installed");
    fs::rename(&bundle.root, &installed).unwrap();
    fs::remove_dir_all(&provider).unwrap();
    fs::rename(&installed, &provider).unwrap();
    LIBRARY_BUNDLE_LOADS.with(|loads| loads.set(0));
    let (program, mut cache) = analyze_package_retaining_library_cache(
        &config,
        &entry,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("consumer analysis");
    let resolver = LibraryResolver::new(config.library_home.as_ref().unwrap());
    let imports: Vec<_> = program
        .entry_node()
        .unwrap()
        .expanded_library_imports
        .iter()
        .filter(|import| import.module.package == "prov")
        .collect();
    assert_eq!(imports.len(), 2, "both provider modules are imported");
    for import in imports {
        let analysis = library_cached_analysis(import, &resolver, &mut cache).unwrap();
        assert_eq!(analysis.analysis_stamp.get(), 0, "bundle HIR admitted");
    }
    assert_eq!(
        LIBRARY_BUNDLE_LOADS.with(|loads| loads.get()),
        1,
        "one bundle load serves every module of the root"
    );
}

#[test]
fn bundled_resource_identity_refuses_used_and_unused_imports() {
    let dir = crate::test_support::test_temp_dir("library-bundle-resource-identity");
    let home = dir.join("home");
    let provider = home.join("prov");
    fs::create_dir_all(provider.join("src")).unwrap();
    fs::write(provider.join("faber.toml"), PROV_MANIFEST).unwrap();
    fs::write(provider.join("src/math.fab"), "fn identity(channel s) → signed ⇥ string { return s.resource_id(\"Connection\") }\n@ public\nfn one() → i32 { return 1 }\n").unwrap();
    let config = Config::default().with_library_home(home.clone());
    let bundle = build_provider_bundle(&config, &provider);
    let installed = home.join("installed");
    fs::rename(&bundle.root, &installed).unwrap();
    fs::remove_dir_all(&provider).unwrap();
    fs::rename(&installed, &provider).unwrap();
    let config = config.with_target(radix_module::codegen::Target::MirClif);
    let entry = dir.join("main.fab");
    for body in ["main {}", "main { print math.one() }"] {
        fs::write(&entry, format!("import from \"prov:math\" math\n{body}\n")).unwrap();
        let errors = analyze_package_retaining_library_cache(
            &config,
            &entry,
            &crate::test_support::test_analysis_seams(),
        )
        .err()
        .expect("resource identity must be refused");
        let ids: Vec<_> = errors
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.diagnostic_id)
            .collect();
        assert_eq!(
            ids,
            [Some(
                radix_module::diagnostics::DiagnosticId::StreamResourceTargetUnsupported
            )]
        );
    }
}
