//! Characterization coverage for library root and export choices (#1880).
//!
//! These tests pin the behavior that exists before any future operator
//! decision about library roots: a manifest may declare an explicit entry
//! whose module is the public facade, or it may declare no entry, in which
//! case the source directory seeds every module as its own root. Downstream
//! packages address library modules by provider specifier (for example
//! `declib:facade` or `plainlib:beta`), so the entry closure of a direct
//! analysis is not the same thing as the addressable public surface.
//!
//! The fixtures deliberately contain:
//!
//! * `declib`: a declared-entry library whose facade re-exports `producer`
//!   and uses `helper` through a private import only. `helper.bump` is
//!   public in its own module, `helper.secret` is unmarked, and
//!   `helper.hidden` is `@ private`. `outside` is a public module that the
//!   facade never imports.
//! * `plainlib`: an entryless library with three independent roots
//!   (`alpha`, `beta`, `gamma`), each exporting a single public name.
//! * an invalid `archive.fab` sibling that a whole-directory direct
//!   analysis must parse (and reject) while a downstream consumer of one
//!   named module still succeeds.
//!
//! Nothing here changes manifest syntax, default selection, public exports,
//! or language semantics; the tests only record the current inventories so
//! a future default change can be judged against them. See
//! `docs/design/library-export-roots.md`.

use super::*;
use crate::discovery::discover_package;
use crate::library::{LibraryInterfaceCache, LibraryResolver, library_interface_export_surface};
use crate::test_support::{test_analysis_seams, test_temp_dir};
use radix_module::semantic::passes::visibility_annotation::VisibilityTier;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

fn write_en(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create fixture parent");
    }
    fs::write(
        path,
        format!("+++ toml\nlocale = \"en\"\n\n+++ faber\n{body}\n"),
    )
    .expect("write fixture file");
}

fn write_lib_manifest(root: &Path, provider: &str, entry: Option<&str>) {
    let entry_line = entry.map_or_else(String::new, |entry| format!("entry = \"{entry}\"\n"));
    fs::write(
        root.join("faber.toml"),
        format!(
            "[package]\nname = \"{provider}\"\nversion = \"0.1.0\"\n\n\
             [library]\nprovider = \"{provider}\"\n\n\
             [paths]\nsource = \"src\"\n{entry_line}\n\
             [build]\nkind = \"lib\"\ntargets = [\"clif\"]\n\n\
             [locale]\nlocale = \"en\"\n"
        ),
    )
    .expect("write library manifest");
}

/// Build the declared-entry `declib` fixture under `home` and return its root.
fn write_declib(home: &Path) -> PathBuf {
    let lib_root = home.join("declib");
    let src = lib_root.join("src");
    fs::create_dir_all(&src).expect("create declib src");
    write_lib_manifest(&lib_root, "declib", Some("facade.fab"));
    write_en(
        &src.join("facade.fab"),
        "import from \"./producer\" public let producer\n\
         import from \"./helper\" let helper\n\n\
         @ public\nfn facade_value() → signed { return helper.bump(2) }\n",
    );
    write_en(
        &src.join("producer.fab"),
        "@ public\nfn produce() → signed { return 2 }\n",
    );
    write_en(
        &src.join("helper.fab"),
        "@ public\nfn bump(signed x) → signed { return x + 1 }\n\n\
         fn secret() → signed { return 7 }\n\n\
         @ private\nfn hidden() → signed { return 8 }\n",
    );
    write_en(
        &src.join("outside.fab"),
        "@ public\nfn outside_value() → signed { return 9 }\n",
    );
    lib_root
}

/// Build the entryless `plainlib` fixture under `home` and return its root.
fn write_plainlib(home: &Path, with_archive: bool) -> PathBuf {
    let lib_root = home.join("plainlib");
    let src = lib_root.join("src");
    fs::create_dir_all(&src).expect("create plainlib src");
    write_lib_manifest(&lib_root, "plainlib", None);
    write_en(
        &src.join("alpha.fab"),
        "@ public\nfn alpha_value() → signed { return 1 }\n",
    );
    write_en(
        &src.join("beta.fab"),
        "@ public\nfn beta_value() → signed { return 2 }\n",
    );
    write_en(
        &src.join("gamma.fab"),
        "@ public\nfn gamma_value() → signed { return 3 }\n",
    );
    if with_archive {
        fs::write(src.join("archive.fab"), "fn broken( {\n").expect("write archive.fab");
    }
    lib_root
}

/// Build a downstream consumer package (a sibling of `libhome`) whose
/// `main.fab` is `body`, and return the consumer root.
fn write_consumer(root: &Path, name: &str, body: &str) -> PathBuf {
    let consumer = root.join(name);
    fs::create_dir_all(consumer.join("src")).expect("create consumer src");
    fs::write(
        consumer.join("faber.toml"),
        "[package]\nname = \"consumer\"\nversion = \"0.1.0\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\nlibrary_home = \"../libhome\"\n\n\
         [build]\nkind = \"bin\"\ntarget = \"clif\"\n\n\
         [locale]\nlocale = \"en\"\n",
    )
    .expect("write consumer manifest");
    write_en(&consumer.join("src/main.fab"), body);
    consumer
}

fn analyze_consumer(home: &Path, consumer: &Path) -> Result<AnalyzedProgram, Vec<Diagnostic>> {
    let config = Config::default().with_library_home(home.to_path_buf());
    analyze_package(&config, consumer, &test_analysis_seams())
}

/// The public export surface of one library module addressed downstream by
/// its provider specifier (for example `declib:facade`).
fn export_surface(home: &Path, specifier: &str, binding: &str) -> BTreeMap<String, VisibilityTier> {
    let resolver = LibraryResolver::new(home);
    let module = resolver
        .resolve(specifier)
        .expect("resolve library specifier")
        .unwrap_or_else(|| panic!("{specifier} must resolve to a module"));
    let import = crate::LibraryImportBinding {
        binding: binding.to_owned(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Public,
        import_span: radix_module::lexer::Span::new(0, 0),
        module,
    };
    let mut cache =
        LibraryInterfaceCache::default().with_locale_loader(crate::test_support::test_locale_pack);
    library_interface_export_surface(&import, &resolver, &mut cache)
        .unwrap_or_else(|diag| panic!("export surface for {specifier}: {diag:?}"))
}

fn node_paths(program: &AnalyzedProgram) -> BTreeSet<PathBuf> {
    program
        .nodes
        .values()
        .map(|node| node.path.clone())
        .collect()
}

fn error_codes(diagnostics: &[Diagnostic]) -> BTreeSet<&'static str> {
    diagnostics.iter().filter_map(|diag| diag.code).collect()
}

#[test]
fn library_export_compat_declared_entry_facade_surface_and_downstream() {
    let dir = test_temp_dir("library-export-compat-declared");
    let root = dir.path().to_path_buf();
    let home = root.join("libhome");
    let lib_root = write_declib(&home);
    let src = lib_root.join("src");
    let facade = src.join("facade.fab");
    let producer = src.join("producer.fab");
    let helper = src.join("helper.fab");
    let outside = src.join("outside.fab");

    // Declared entry: discovery selects the facade file as the one entry.
    let spec = discover_package(&lib_root).expect("discover declib");
    assert!(spec.manifest_backed);
    assert!(!spec.explicit_file_input);
    assert_eq!(spec.entry, facade);
    assert_eq!(spec.source_root, src);

    // Direct analysis through the declared entry file loads exactly the
    // entry closure: facade, its re-exported producer, and its privately
    // imported helper. The public `outside` module is not in that closure.
    let program = analyze_package(&Config::default(), &facade, &test_analysis_seams())
        .expect("declared-entry facade analyzes through helper.bump(signed)");
    assert_eq!(
        program.entry_node().map(|node| node.path.clone()),
        Some(facade.clone()),
        "the declared entry is the entry node"
    );
    let closure = BTreeSet::from([facade.clone(), producer.clone(), helper.clone()]);
    assert_eq!(node_paths(&program), closure);
    assert_eq!(program.imports.source_closure().roots(), &closure);
    assert_eq!(program.imports.source_closure().local_inputs(), closure);
    assert!(!closure.contains(&outside));

    // The facade's downstream surface is its own public value plus the
    // public re-export, flattened one level: `{facade_value, producer,
    // producer.produce}`, every entry Public. The privately imported
    // helper contributes nothing: neither `helper.bump` (public in its own
    // module but not re-exported), nor the unmarked `secret`, nor the
    // `@ private` `hidden` appear in any spelling. The unimported
    // `outside` module contributes nothing to the facade surface either.
    let facade_surface = export_surface(&home, "declib:facade", "facade");
    assert_eq!(
        facade_surface,
        BTreeMap::from([
            ("facade_value".to_owned(), VisibilityTier::Public),
            ("producer".to_owned(), VisibilityTier::Public),
            ("producer.produce".to_owned(), VisibilityTier::Public),
        ])
    );
    for absent in [
        "bump",
        "secret",
        "hidden",
        "helper",
        "helper.bump",
        "helper.secret",
        "helper.hidden",
        "outside",
        "outside_value",
    ] {
        assert!(
            !facade_surface.contains_key(absent),
            "{absent} must not be in the facade surface: {facade_surface:?}"
        );
    }

    // At its own module boundary the helper surface keeps only the public
    // bump; the unmarked and `@ private` declarations are absent.
    assert_eq!(
        export_surface(&home, "declib:helper", "helper"),
        BTreeMap::from([("bump".to_owned(), VisibilityTier::Public)]),
        "unmarked and @ private helper declarations must not be exported"
    );

    // A public module outside the entry closure is still addressable
    // downstream by specifier, with its own single-name surface.
    assert_eq!(
        export_surface(&home, "declib:outside", "outside"),
        BTreeMap::from([("outside_value".to_owned(), VisibilityTier::Public)])
    );

    // Downstream: the facade value resolves across the package seam.
    let facade_consumer = write_consumer(
        &root,
        "consumer-facade",
        "import from \"declib:facade\" let facade\n\n\
         main { print facade.facade_value() }\n",
    );
    analyze_consumer(&home, &facade_consumer)
        .expect("downstream consumer of declib:facade succeeds");

    // Downstream: the module outside the entry closure resolves too.
    let outside_consumer = write_consumer(
        &root,
        "consumer-outside",
        "import from \"declib:outside\" let { outside_value }\n\n\
         main { print outside_value() }\n",
    );
    analyze_consumer(&home, &outside_consumer)
        .expect("downstream consumer of declib:outside succeeds despite the entry closure");

    // Downstream: selectively importing the unmarked helper declaration is
    // rejected as a missing member of the export surface (E0578).
    let secret_consumer = write_consumer(
        &root,
        "consumer-secret",
        "import from \"declib:helper\" let { secret }\n\n\
         main { print secret() }\n",
    );
    let Err(diagnostics) = analyze_consumer(&home, &secret_consumer) else {
        panic!("selective import of the private helper secret must fail");
    };
    assert!(
        error_codes(&diagnostics).contains("E0578"),
        "expected E0578 for the secret selective import, got {diagnostics:?}"
    );
}

#[test]
fn library_export_compat_entryless_three_roots_and_single_root_loss() {
    let dir = test_temp_dir("library-export-compat-entryless");
    let root = dir.path().to_path_buf();
    let home = root.join("libhome");
    let lib_root = write_plainlib(&home, false);
    let src = lib_root.join("src");
    let alpha = src.join("alpha.fab");
    let beta = src.join("beta.fab");
    let gamma = src.join("gamma.fab");

    // Entryless selection: with no manifest entry, discovery falls back to
    // the source directory itself as the entry anchor.
    let spec = discover_package(&lib_root).expect("discover plainlib");
    assert!(spec.manifest_backed);
    assert_eq!(spec.entry, spec.source_root);
    assert_eq!(spec.source_root, src);

    // Direct analysis seeds the whole source directory: there is no entry
    // node, and alpha, beta, and gamma are the three roots and nodes.
    let program = analyze_package(&Config::default(), &lib_root, &test_analysis_seams())
        .expect("entryless plainlib analyzes");
    assert_eq!(program.entry, None, "entryless analysis has no entry node");
    let expected = BTreeSet::from([alpha.clone(), beta.clone(), gamma.clone()]);
    assert_eq!(node_paths(&program), expected);
    assert_eq!(program.imports.source_closure().roots(), &expected);
    let root_paths: BTreeSet<PathBuf> = program
        .roots
        .iter()
        .map(|id| {
            program
                .nodes
                .get(id)
                .unwrap_or_else(|| panic!("root {id:?} must have a node"))
                .path
                .clone()
        })
        .collect();
    assert_eq!(root_paths, expected);

    // Each root's downstream surface is its single public name.
    let alpha_surface = export_surface(&home, "plainlib:alpha", "alpha");
    let beta_surface = export_surface(&home, "plainlib:beta", "beta");
    let gamma_surface = export_surface(&home, "plainlib:gamma", "gamma");
    assert_eq!(
        alpha_surface,
        BTreeMap::from([("alpha_value".to_owned(), VisibilityTier::Public)])
    );
    assert_eq!(
        beta_surface,
        BTreeMap::from([("beta_value".to_owned(), VisibilityTier::Public)])
    );
    assert_eq!(
        gamma_surface,
        BTreeMap::from([("gamma_value".to_owned(), VisibilityTier::Public)])
    );

    // Single-root loss, stated explicitly: the union of the three roots is
    // the library's current public inventory, and collapsing the entryless
    // default to any single root would silently lose the other roots'
    // exports. Pinning the alpha-only loss as the concrete example.
    let mut union: BTreeSet<String> = BTreeSet::new();
    for surface in [&alpha_surface, &beta_surface, &gamma_surface] {
        union.extend(surface.keys().cloned());
    }
    assert_eq!(
        union,
        BTreeSet::from([
            "alpha_value".to_owned(),
            "beta_value".to_owned(),
            "gamma_value".to_owned()
        ])
    );
    let alpha_only: BTreeSet<String> = alpha_surface.keys().cloned().collect();
    let lost_under_alpha_only: BTreeSet<String> = union.difference(&alpha_only).cloned().collect();
    assert_eq!(
        lost_under_alpha_only,
        BTreeSet::from(["beta_value".to_owned(), "gamma_value".to_owned()]),
        "a single-root (alpha) assumption would lose beta_value and gamma_value"
    );

    // Downstream: consumers of the non-alpha roots succeed today, which is
    // exactly the compatibility a single-root default would break.
    let consumer = write_consumer(
        &root,
        "consumer-plainlib",
        "import from \"plainlib:beta\" let { beta_value }\n\
         import from \"plainlib:gamma\" let { gamma_value }\n\n\
         main { print beta_value() + gamma_value() }\n",
    );
    analyze_consumer(&home, &consumer)
        .expect("downstream consumer of plainlib:beta and plainlib:gamma succeeds");
}

#[test]
fn library_export_compat_entryless_archive_fails_direct_but_downstream_beta_succeeds() {
    let dir = test_temp_dir("library-export-compat-archive");
    let root = dir.path().to_path_buf();
    let home = root.join("libhome");
    let lib_root = write_plainlib(&home, true);
    let archive = lib_root.join("src/archive.fab");

    // Direct entryless analysis seeds every .fab file under the source
    // root, so the invalid archive sibling fails the whole analysis with
    // the parser's E0421 (expected type name) and E0112 (block end) codes.
    let Err(diagnostics) = analyze_package(&Config::default(), &lib_root, &test_analysis_seams())
    else {
        panic!("entryless direct analysis must fail on the invalid archive sibling");
    };
    let codes = error_codes(&diagnostics);
    assert!(
        codes.contains("E0421") && codes.contains("E0112"),
        "expected E0421 and E0112 for the invalid archive, got {codes:?} from {diagnostics:?}"
    );
    // The fixture file itself is untouched by the failed analysis.
    assert_eq!(fs::read_to_string(&archive).unwrap(), "fn broken( {\n");

    // Downstream, the same library is loaded per named module: beta's
    // interface resolves and a consumer of plainlib:beta still succeeds,
    // because the archive is outside beta's import closure.
    assert_eq!(
        export_surface(&home, "plainlib:beta", "beta"),
        BTreeMap::from([("beta_value".to_owned(), VisibilityTier::Public)])
    );
    let consumer = write_consumer(
        &root,
        "consumer-beta-archive",
        "import from \"plainlib:beta\" let { beta_value }\n\n\
         main { print beta_value() }\n",
    );
    analyze_consumer(&home, &consumer)
        .expect("downstream consumer of plainlib:beta succeeds despite the archive sibling");
}
