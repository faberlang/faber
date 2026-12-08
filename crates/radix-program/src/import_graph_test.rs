use super::*;
use crate::discovery::PackageSpec;
use crate::library::{LibraryResolver, LockedLibraryPackage};
use radix_module::diagnostics::DiagnosticId;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

fn temp_root(label: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!(
        "radix-program-import-graph-{label}-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    fs::create_dir_all(&path).expect("mkdir");
    path
}

fn repository_temp_root(label: &str) -> PathBuf {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
        ".radix-program-import-graph-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos()
    ));
    fs::create_dir_all(&path).expect("mkdir");
    path
}

fn parse_file(path: PathBuf, source: &str) -> PackageFile {
    parse_file_with_locale_pack(path, source, &radix_module::locale::latin_locale_pack())
}

fn parse_file_with_locale_pack(
    path: PathBuf,
    source: &str,
    locale_pack: &radix_module::locale::LocalePack,
) -> PackageFile {
    let lex = radix_module::lexer::lex_with_locale_pack(source, locale_pack);
    assert!(lex.success(), "lex failed for {path:?}");
    let parse = radix_module::parser::parse_with_options(
        lex,
        radix_module::parser::ParseOptions {
            allow_bodyless_functions: false,
            ..radix_module::parser::ParseOptions::default()
        },
    );
    assert!(parse.success(), "parse failed for {path:?}");
    PackageFile {
        path,
        module_segments: Vec::new(),
        raw_source: source.to_owned(),
        source: source.to_owned(),
        body_byte_offset: 0,
        has_program: true,
        ir_sections: Vec::new(),
        section_warnings: Vec::new(),
        frontmatter: None,
        locale_pack: None,
        locale_declared: false,
        edition: radix_module::diagnostics::Edition::DEFAULT,
        program: parse.program.expect("program"),
        interner: parse.interner,
        library_imports: Vec::new(),
        expanded_library_imports: Vec::new(),
        default_import_names: std::collections::BTreeMap::new(),
    }
}

fn spec(source_root: PathBuf, entry: PathBuf) -> PackageSpec {
    PackageSpec {
        package_root: source_root.clone(),
        source_root,
        entry,
        templates: BTreeMap::new(),
        manifest_backed: false,
        explicit_file_input: false,
        entry_import_dir: None,
    }
}

// ── resolve_import ─────────────────────────────────────────────────────────

#[test]
fn resolve_import_local_relative_module() {
    let root = temp_root("local-relative");
    fs::write(root.join("lib.fab"), "functio f() → vacuum { tacet }\n").unwrap();
    let from_file = root.join("main.fab");
    let package = spec(root.clone(), from_file.clone());
    let resolver = LibraryResolver::with_optional_home(None);

    match resolve_import(&package, &resolver, &from_file, "./lib") {
        ImportResolution::Local(target) | ImportResolution::Template { path: target, .. } => {
            assert!(target.ends_with("lib.fab"), "target: {target:?}");
        }
        other => panic!("expected local resolution, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_local_source_root_form() {
    let root = temp_root("local-source-root");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("src/math.fab"),
        "functio f() → vacuum { tacet }\n",
    )
    .unwrap();
    let from_file = root.join("src/main.fab");
    let package = spec(root.join("src"), from_file.clone());
    let resolver = LibraryResolver::with_optional_home(None);

    match resolve_import(&package, &resolver, &from_file, "math") {
        ImportResolution::Local(target) | ImportResolution::Template { path: target, .. } => {
            assert!(target.ends_with("src/math.fab"), "target: {target:?}");
        }
        other => panic!("expected local resolution, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

// ── G1-U1: canonicalize-and-contain on local import arms ───────────────────

#[test]
fn resolve_import_local_parent_import_inside_package_resolves() {
    // Containment is decided on the resolved path, not the spelling: a legal
    // in-package `../` import must keep resolving.
    let root = temp_root("local-parent-inside");
    fs::create_dir_all(root.join("sub")).unwrap();
    fs::write(root.join("b.fab"), "functio f() → vacuum { tacet }\n").unwrap();
    let from_file = root.join("sub/a.fab");
    let package = spec(root.clone(), from_file.clone());
    let resolver = LibraryResolver::with_optional_home(None);

    match resolve_import(&package, &resolver, &from_file, "../b") {
        ImportResolution::Local(target) | ImportResolution::Template { path: target, .. } => {
            assert!(target.ends_with("b.fab"), "target: {target:?}");
        }
        other => panic!("expected in-package parent import to resolve, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_local_parent_escape_rejected() {
    // The escape target exists on disk, so only containment can reject it.
    let root = temp_root("local-parent-escape");
    fs::create_dir_all(root.join("pkg")).unwrap();
    fs::write(root.join("outside.fab"), "functio f() → vacuum { tacet }\n").unwrap();
    let from_file = root.join("pkg/main.fab");
    let package = spec(root.join("pkg"), from_file.clone());
    let resolver = LibraryResolver::with_optional_home(None);

    match resolve_import(&package, &resolver, &from_file, "../outside") {
        ImportResolution::Error(diag) => {
            assert_eq!(
                diag.diagnostic_id,
                Some(DiagnosticId::PackageBuildFailed),
                "{diag:?}"
            );
            assert_eq!(diag.issue(), Some("package_import_escape"), "{diag:?}");
        }
        other => panic!("expected parent-escape rejection, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_bare_escape_rejected() {
    // Bare source-root arm: a specifier that normalizes out of the source root
    // is rejected even though it begins with no traversal-looking prefix.
    let root = temp_root("bare-escape");
    fs::create_dir_all(root.join("src/a")).unwrap();
    fs::write(root.join("outside.fab"), "functio f() → vacuum { tacet }\n").unwrap();
    let from_file = root.join("src/main.fab");
    let package = spec(root.join("src"), from_file.clone());
    let resolver = LibraryResolver::with_optional_home(None);

    match resolve_import(&package, &resolver, &from_file, "a/../../outside") {
        ImportResolution::Error(diag) => {
            assert_eq!(
                diag.diagnostic_id,
                Some(DiagnosticId::PackageBuildFailed),
                "{diag:?}"
            );
            assert_eq!(diag.issue(), Some("package_import_escape"), "{diag:?}");
        }
        other => panic!("expected bare-escape rejection, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[cfg(unix)]
#[test]
fn resolve_import_local_symlink_escape_rejected() {
    // An in-tree symlink whose target lives outside the package root resolves
    // through `is_file` but must be rejected before the target is read.
    let root = temp_root("local-symlink-escape");
    fs::create_dir_all(root.join("pkg")).unwrap();
    fs::write(root.join("secret.fab"), "functio f() → vacuum { tacet }\n").unwrap();
    std::os::unix::fs::symlink(root.join("secret.fab"), root.join("pkg/link.fab")).unwrap();
    let from_file = root.join("pkg/main.fab");
    let package = spec(root.join("pkg"), from_file.clone());
    let resolver = LibraryResolver::with_optional_home(None);

    match resolve_import(&package, &resolver, &from_file, "./link") {
        ImportResolution::Error(diag) => {
            assert_eq!(
                diag.diagnostic_id,
                Some(DiagnosticId::PackageBuildFailed),
                "{diag:?}"
            );
            assert_eq!(diag.issue(), Some("package_import_escape"), "{diag:?}");
        }
        other => panic!("expected symlink-escape rejection, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_relative_inside_template_base_resolves() {
    // A module reached through a §template base lives outside the package root
    // by design; its own relative sibling imports must keep resolving.
    let root = temp_root("template-base-relative");
    let pkg = root.join("pkg");
    let shared = root.join("shared/gnu");
    fs::create_dir_all(&pkg).unwrap();
    fs::create_dir_all(&shared).unwrap();
    fs::write(
        shared.join("format.fab"),
        "functio f() → vacuum { tacet }\n",
    )
    .unwrap();
    let from_file = shared.join("stdio.fab");
    let mut package = spec(pkg.clone(), pkg.join("main.fab"));
    package.templates.insert("gnu".to_owned(), shared.clone());
    let resolver = LibraryResolver::with_optional_home(None);

    match resolve_import(&package, &resolver, &from_file, "./format") {
        ImportResolution::Local(target) | ImportResolution::Template { path: target, .. } => {
            assert!(target.ends_with("format.fab"), "target: {target:?}");
        }
        other => panic!("expected template-base sibling import to resolve, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_self_provider_module_is_local() {
    let root = temp_root("self-provider");
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(root.join("src/dom.fab"), "fn f() → vacuum { tacet }\n").unwrap();
    let from_file = root.join("src/app.fab");
    let package = spec(root.join("src"), from_file.clone());
    let mut locked = BTreeMap::new();
    locked.insert(
        "web".to_owned(),
        LockedLibraryPackage {
            name: "web".to_owned(),
            version: "0.1.0".to_owned(),
            interface_root: root.join("src"),
        },
    );
    let resolver =
        LibraryResolver::with_optional_home(None).with_package_lock(BTreeMap::new(), locked);

    match resolve_import(&package, &resolver, &from_file, "web:dom") {
        ImportResolution::Local(target) | ImportResolution::Template { path: target, .. } => {
            assert!(
                target.ends_with("src/dom.fab"),
                "self-provider import must resolve in-tree: {target:?}"
            );
        }
        other => panic!("expected local self-import, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_external_provider_stays_library() {
    let root = temp_root("external-provider");
    fs::create_dir_all(root.join("prov/src")).unwrap();
    fs::create_dir_all(root.join("app/src")).unwrap();
    fs::write(root.join("prov/src/mod.fab"), "fn f() → vacuum { tacet }\n").unwrap();
    let from_file = root.join("app/src/main.fab");
    let package = spec(root.join("app/src"), from_file.clone());
    let resolver = LibraryResolver::new(&root);

    match resolve_import(&package, &resolver, &from_file, "prov:mod") {
        ImportResolution::Library(module) => {
            assert_eq!(module.package, "prov");
            assert!(module.interface_path.ends_with("prov/src/mod.fab"));
        }
        other => panic!("expected external library resolution, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_nested_library_under_consumer_dir_stays_library() {
    // Manifestless consumer at `<root>/main.fab` with `with_library_home(<root>/lib)`
    // used to prefix-match `testlib` as a self-import because source_root is
    // `<root>`. The library has its own faber.toml and must stay Library.
    let root = temp_root("nested-lib-under-consumer");
    fs::create_dir_all(root.join("lib/testlib/src")).unwrap();
    fs::write(
        root.join("lib/testlib/faber.toml"),
        r#"[package]
name = "testlib"
version = "0.1.0"
edition = "balbus"

[library]
provider = "testlib"

[paths]
source = "src"

[build]
kind = "lib"
target = "clif"
targets = ["clif"]
"#,
    )
    .unwrap();
    fs::write(
        root.join("lib/testlib/src/outer.fab"),
        "functio computa(numerus value) → numerus {\n    redde value + 1\n}\n",
    )
    .unwrap();
    let from_file = root.join("main.fab");
    let package = spec(root.clone(), from_file.clone());
    let resolver = LibraryResolver::new(root.join("lib"));

    match resolve_import(&package, &resolver, &from_file, "testlib:outer") {
        ImportResolution::Library(module) => {
            assert_eq!(module.package, "testlib");
            assert!(
                module.interface_path.ends_with("lib/testlib/src/outer.fab"),
                "interface: {:?}",
                module.interface_path
            );
        }
        other => panic!("expected external nested library, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_library_provider() {
    let root = temp_root("library-provider");
    fs::create_dir_all(root.join("prov/src")).unwrap();
    fs::write(
        root.join("prov/src/mod.fab"),
        "functio f() → vacuum { tacet }\n",
    )
    .unwrap();
    let package = spec(root.join("app"), root.join("app/main.fab"));
    let resolver = LibraryResolver::new(&root);

    match resolve_import(&package, &resolver, &root.join("app/main.fab"), "prov:mod") {
        ImportResolution::Library(module) => {
            assert_eq!(module.package, "prov");
            assert!(module.interface_path.ends_with("prov/src/mod.fab"));
        }
        other => panic!("expected library resolution, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_unsupported_at_prefixed_and_url() {
    let root = temp_root("unsupported");
    fs::create_dir_all(root.join("src")).unwrap();
    let package = spec(root.join("src"), root.join("src/main.fab"));
    let resolver = LibraryResolver::with_optional_home(None);
    let from_file = root.join("src/main.fab");

    assert!(matches!(
        resolve_import(&package, &resolver, &from_file, "@imperia"),
        ImportResolution::Unsupported
    ));
    // `://` specifiers are provider-shaped: the provider segment parses, the
    // module path is malformed, so the resolver reports an invalid specifier.
    assert!(matches!(
        resolve_import(&package, &resolver, &from_file, "https://example.com/x"),
        ImportResolution::Error(_)
    ));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_proba_specifier_is_forbidden() {
    let root = temp_root("proba-forbidden");
    let package = spec(root.clone(), root.join("main.fab"));
    let resolver = LibraryResolver::with_optional_home(None);
    let from_file = root.join("main.fab");

    match resolve_import(&package, &resolver, &from_file, "helpers.proba") {
        ImportResolution::Error(diag) => {
            assert_eq!(diag.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
            assert_eq!(diag.issue(), Some("proba_import_forbidden"));
        }
        other => panic!("expected proba-import error, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_proba_local_target_is_forbidden() {
    let root = temp_root("proba-local-target");
    fs::write(root.join("helpers.proba"), "probandum \"h\" {}\n").unwrap();
    let package = spec(root.clone(), root.join("main.fab"));
    let resolver = LibraryResolver::with_optional_home(None);
    let from_file = root.join("main.fab");

    // An explicit `.proba` specifier that names a real on-disk test source is
    // rejected before any local resolution runs.
    match resolve_import(&package, &resolver, &from_file, "./helpers.proba") {
        ImportResolution::Error(diag) => {
            assert_eq!(diag.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
            assert_eq!(diag.issue(), Some("proba_import_forbidden"));
        }
        other => panic!("expected proba-import error, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_kernel_import_is_script_mode_only() {
    let root = temp_root("kernel");
    let package = spec(root.clone(), root.join("main.fab"));
    let resolver = LibraryResolver::with_optional_home(None);
    let from_file = root.join("main.fab");

    match resolve_import(&package, &resolver, &from_file, "faber:kernel") {
        ImportResolution::Error(diag) => {
            assert_eq!(diag.diagnostic_id, Some(DiagnosticId::PackageBuildFailed));
            assert_eq!(diag.issue(), Some("kernel_import_script_mode_only"));
        }
        other => panic!("expected kernel-import error, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn resolve_import_library_resolve_error_is_diagnostic() {
    let root = temp_root("library-error");
    let package = spec(root.clone(), root.join("main.fab"));
    let resolver = LibraryResolver::with_optional_home(None);
    let from_file = root.join("main.fab");

    match resolve_import(&package, &resolver, &from_file, "prov:mod") {
        ImportResolution::Error(diag) => {
            assert_eq!(diag.diagnostic_id, Some(DiagnosticId::MissingLibraryHome));
        }
        other => panic!("expected library resolve error, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

// ── template import traversal (S10-1, F-046 parity) ───────────────────────

#[test]
fn resolve_template_import_rejects_traversal_in_rest() {
    // resolve_template_import joins the manifest value as-is, so pin an
    // absolute base; the base escapes the package root by design (live
    // fixture: gnu=../../common/gnu), only the rest segment is guarded.
    let root = temp_root("template-traversal");
    let pkg = root.join("pkg");
    fs::create_dir_all(pkg.join("src")).unwrap();
    fs::create_dir_all(root.join("shared/gnu")).unwrap();
    fs::write(
        root.join("shared/gnu/inner.fab"),
        "functio f() → vacuum { tacet }\n",
    )
    .unwrap();
    // The traversal target exists on disk, so only the resolver guard can
    // reject the import.
    fs::write(root.join("outside.fab"), "functio f() → vacuum { tacet }\n").unwrap();

    let mut package = spec(pkg.clone(), pkg.join("src/main.fab"));
    package
        .templates
        .insert("gnu".to_owned(), root.join("shared/gnu"));
    let resolver = LibraryResolver::with_optional_home(None);
    let from_file = pkg.join("src/main.fab");

    match resolve_import(&package, &resolver, &from_file, "§gnu/inner.fab") {
        ImportResolution::Template { alias, path } => {
            assert_eq!(alias, "gnu");
            assert!(path.ends_with("inner.fab"), "target: {path:?}");
        }
        other => panic!("expected template resolution retaining its alias, got {other:?}"),
    }

    match resolve_import(&package, &resolver, &from_file, "§gnu/../../outside.fab") {
        ImportResolution::Unsupported => {}
        ImportResolution::Local(target) | ImportResolution::Template { path: target, .. } => {
            panic!("template rest traversal resolved outside its scope: {target:?}")
        }
        other => panic!("expected traversal rest to be rejected, got {other:?}"),
    }
    let _ = fs::remove_dir_all(&root);
}

#[cfg(feature = "hir-rust")]
#[test]
fn template_import_rust_output_is_independent_of_package_location() {
    fn copy_tree(source: &std::path::Path, destination: &std::path::Path) {
        fs::create_dir_all(destination).expect("create copied directory");
        for entry in fs::read_dir(source).expect("read fixture directory") {
            let entry = entry.expect("fixture entry");
            let target = destination.join(entry.file_name());
            if entry.file_type().expect("fixture type").is_dir() {
                copy_tree(&entry.path(), &target);
            } else {
                fs::copy(entry.path(), target).expect("copy fixture file");
            }
        }
    }

    fn emit(package_dir: &std::path::Path) -> String {
        let seams = crate::test_support::test_analysis_seams();
        let config = radix_module::driver::Config::default()
            .with_target(radix_module::codegen::Target::HirRust);
        let analyzed = crate::analyze::analyze_package(&config, package_dir, &seams)
            .unwrap_or_else(|diagnostics| panic!("package analysis failed: {diagnostics:?}"));
        let resolver = analyzed.library_resolver.clone();
        let result = crate::rust_target::compile_package_rust(
            analyzed,
            &resolver,
            None,
            seams.locale_loader,
            None,
        );
        assert!(
            !result
                .compile_result
                .diagnostics
                .iter()
                .any(radix_module::Diagnostic::is_error),
            "Rust emission failed: {:?}",
            result.compile_result.diagnostics
        );
        match result.compile_result.output {
            Some(radix_module::Output::Rust(output)) => output.code,
            _ => panic!("expected Rust output"),
        }
    }

    let first_root = temp_root("template-rust-first");
    let second_root = temp_root("template-rust-second");
    let first_package = first_root.join("consumer");
    fs::create_dir_all(first_package.join("src")).expect("create package source");
    fs::create_dir_all(first_root.join("shared")).expect("create template source");
    fs::write(
        first_package.join("faber.toml"),
        r#"
[package]
name = "stable-template-import"
version = "0.1.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[paths.templates]
common = "../shared"

[locale]
locale = "en"
"#,
    )
    .expect("write package manifest");
    fs::write(
        first_package.join("src/main.fab"),
        "import from \"§common/helper\" helper\n\nmain {\n    print helper.value()\n}\n",
    )
    .expect("write package entry");
    fs::write(
        first_root.join("shared/helper.fab"),
        "@ public\nfn value() → int {\n    return 7\n}\n",
    )
    .expect("write template module");

    let second_package = second_root.join("consumer");
    copy_tree(&first_package, &second_package);
    copy_tree(&first_root.join("shared"), &second_root.join("shared"));

    let first_code = emit(&first_package);
    let second_code = emit(&second_package);
    assert_eq!(first_code, second_code, "location changed emitted Rust");
    for root in [&first_root, &second_root] {
        let unique_component = root
            .file_name()
            .expect("temporary root name")
            .to_string_lossy();
        let unique_module = crate::modules::sanitize_rust_module_ident(&unique_component);
        assert!(
            !first_code.contains(&unique_module),
            "output contains a temp-directory-derived module {unique_module}:\n{first_code}"
        );
    }
    assert!(
        first_code.contains("pub mod common") || first_code.contains("mod common"),
        "template alias should name the emitted module:\n{first_code}"
    );

    let _ = fs::remove_dir_all(first_root);
    let _ = fs::remove_dir_all(second_root);
}

// ── cycle detection ────────────────────────────────────────────────────────

#[test]
fn detect_import_cycles_reports_cycle_with_diagnostic() {
    let root = temp_root("cycle");
    fs::write(root.join("a.fab"), "importa ex \"./b\" b\n").unwrap();
    fs::write(root.join("b.fab"), "importa ex \"./a\" a\n").unwrap();
    let package = spec(root.clone(), root.join("a.fab"));
    let files = vec![
        parse_file(root.join("a.fab"), "importa ex \"./b\" b\n"),
        parse_file(root.join("b.fab"), "importa ex \"./a\" a\n"),
    ];

    let diagnostics = detect_import_cycles(&package, &files);
    assert!(
        diagnostics.iter().any(|diag| {
            diag.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
                && diag.issue() == Some("package_import_cycle")
        }),
        "expected an import-cycle diagnostic, got {diagnostics:?}"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn detect_import_cycles_clean_graph_has_no_diagnostics() {
    let root = temp_root("clean");
    fs::write(root.join("a.fab"), "importa ex \"./b\" b\n").unwrap();
    fs::write(root.join("b.fab"), "functio f() → vacuum { tacet }\n").unwrap();
    let package = spec(root.clone(), root.join("a.fab"));
    let files = vec![
        parse_file(root.join("a.fab"), "importa ex \"./b\" b\n"),
        parse_file(root.join("b.fab"), "functio f() → vacuum { tacet }\n"),
    ];

    assert!(detect_import_cycles(&package, &files).is_empty());
    let _ = fs::remove_dir_all(&root);
}

// ── library resolve diagnostics ────────────────────────────────────────────

#[test]
fn provider_specifier_invalid_diagnostic_carries_issue_and_reason() {
    let resolver = LibraryResolver::with_optional_home(None);
    let err = resolver
        .resolve("norma:a/../b")
        .expect_err("dot-dot module segment must be rejected");

    let diagnostic = library_resolve_diagnostic(Path::new("main.fab"), err);

    assert_eq!(
        diagnostic.diagnostic_id,
        Some(DiagnosticId::PackageBuildFailed),
        "the failure must stay machine-identifiable: {diagnostic:?}"
    );
    assert_eq!(
        diagnostic.issue(),
        Some("invalid_library_specifier"),
        "the failure must stay machine-identifiable: {diagnostic:?}"
    );
    let arg = |name: &str| {
        diagnostic
            .args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.as_str())
    };
    assert_eq!(arg("specifier"), Some("norma:a/../b"));
    assert_eq!(
        arg("reason"),
        Some("module path must not contain empty, dot, or dot-dot segments")
    );
}

// ── import_aliases: which imports can back a mount target ──────────────────

#[test]
fn build_mount_plan_accepts_formatted_braced_cli_with_inferred_module_import() {
    let root = repository_temp_root("mount-formatted-cli");
    let entry_path = root.join("main.fab");
    let module_path = root.join("jobs.fab");
    let entry_source = r#"
import from "./jobs"

@ cli { name = "tool" }
@ commands "jobs" ex jobs
main args args {
}
"#;
    let module_source = r#"
@ command { name = "run" }
fn run() args args → void {
    print "running"
}
"#;
    fs::write(&entry_path, entry_source).expect("write entry");
    fs::write(&module_path, module_source).expect("write mounted module");
    let english = radix_module::locale::LocalePack::from_toml_path(
        radix_module::locale::workspace_locale_pack_path("en"),
    )
    .expect("load English locale");
    let files = vec![
        parse_file_with_locale_pack(entry_path.clone(), entry_source, &english),
        parse_file_with_locale_pack(module_path.clone(), module_source, &english),
    ];

    let plan =
        build_mount_plan(&spec(root.clone(), entry_path), &files).unwrap_or_else(|diagnostics| {
            panic!("expected formatted mount to succeed: {diagnostics:?}")
        });

    let root_cli = plan.root_cli.expect("root CLI plan");
    assert_eq!(root_cli.commands.len(), 1);
    assert_eq!(
        root_cli.commands[0].path,
        vec!["jobs".to_owned(), "run".to_owned()]
    );
    assert_eq!(plan.module_cli.len(), 1);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn collect_root_mounts_still_rejects_mounts_off_the_cli_entry() {
    let source = r#"
@ cli { name = "tool" }
main args args {
}

@ commands "jobs" ex jobs
fn stray() {
}
"#;
    let english = radix_module::locale::LocalePack::from_toml_path(
        radix_module::locale::workspace_locale_pack_path("en"),
    )
    .expect("load English locale");
    let file = parse_file_with_locale_pack(PathBuf::from("main.fab"), source, &english);
    let mut diagnostics = Vec::new();

    let mounts = collect_root_mounts(&file, &mut diagnostics);

    assert!(mounts.is_empty());
    assert_eq!(diagnostics.len(), 1);
    assert!(diagnostics[0].is_error());
}

#[test]
fn import_aliases_module_bindings_mount_aliased_values_do_not() {
    let root = temp_root("mount-aliases");
    fs::write(root.join("jobs.fab"), "functio f() → vacuum { tacet }\n").unwrap();
    let from_file = root.join("main.fab");
    let package = spec(root.clone(), from_file.clone());

    let aliases = import_aliases(
        &package,
        &parse_file(from_file.clone(), "importa ex \"./jobs\" sit jobs\n"),
    );
    assert!(aliases.module_aliases.contains_key("jobs"), "{aliases:?}");
    assert!(!aliases.aliased_bindings.contains("jobs"), "{aliases:?}");

    // The canonical re-emitter omits the binding when it matches the path-derived
    // default, so the inferred form must classify the same way.
    let aliases = import_aliases(
        &package,
        &parse_file(from_file.clone(), "importa ex \"./jobs\"\n"),
    );
    assert!(aliases.module_aliases.contains_key("jobs"), "{aliases:?}");
    assert!(!aliases.aliased_bindings.contains("jobs"), "{aliases:?}");

    let aliases = import_aliases(
        &package,
        &parse_file(from_file.clone(), "importa ex \"./jobs\" * ut jobs\n"),
    );
    assert!(aliases.module_aliases.contains_key("jobs"), "{aliases:?}");

    // An explicit alias binds one exported value, never the module namespace.
    let aliases = import_aliases(
        &package,
        &parse_file(from_file.clone(), "importa ex \"./jobs\" f ut jobs\n"),
    );
    assert!(!aliases.module_aliases.contains_key("jobs"), "{aliases:?}");
    assert!(aliases.aliased_bindings.contains("jobs"), "{aliases:?}");

    let aliases = import_aliases(
        &package,
        &parse_file(from_file.clone(), "importa ex \"./jobs\" sit { f }\n"),
    );
    assert!(!aliases.module_aliases.contains_key("jobs"), "{aliases:?}");
    assert!(!aliases.aliased_bindings.contains("jobs"), "{aliases:?}");

    let _ = fs::remove_dir_all(&root);
}
