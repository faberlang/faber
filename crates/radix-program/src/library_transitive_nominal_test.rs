//! B10: a library module analyzed as a dependency (package mode) must remap
//! imported union variant payloads that name a nominal from a module it does
//! not import directly.
//!
//! `consumer` imports only `tensor`; `tensor.TensorError.ShapeFailure` carries
//! a `shape.ShapeError` payload. File mode already installs the transitive
//! `shape` interface; the library-cache analysis used when a package imports
//! `lib10:consumer` installed only direct imports, so the payload failed
//! remap and the variant lost its own field (arity 1 instead of shared
//! `message` + `inner`) and dropped out of the coverage variant list.

use crate::analyze::analyze_package;
use crate::library::*;
use radix_module::diagnostics::DiagnosticId;
use radix_module::driver::Config;
use std::fs;
use std::path::Path;

const LIB_MANIFEST: &str = r#"
[package]
name = "lib10"
version = "1.0.0"
edition = "balbus"

[library]
provider = "lib10"

[paths]
source = "src"

[build]
kind = "lib"
targets = ["clif"]

[reader]
locale = "en"
"#;

const SHAPE_SOURCE: &str = "
@ public
union ShapeError {
    @ shared
    string message

    Bad
}
";

const TENSOR_SOURCE: &str = r#"
import from "lib10:shape" shape

@ public
union TensorError {
    @ shared
    string message

    InvalidShape,
    ShapeFailure {
        shape.ShapeError inner
    }
}
"#;

fn consumer_source(shape_failure_arm: &str) -> String {
    format!(
        r#"
import from "lib10:tensor" tensor

@ public
fn describe(tensor.TensorError err) → string {{
    match err {{
        case tensor.TensorError.InvalidShape let message {{
            return message
        }}
{shape_failure_arm}
    }}
}}
"#
    )
}

const MAIN_SOURCE: &str = r#"+++
locale = "en"
+++
import from "lib10:consumer" consumer
import from "lib10:tensor" tensor

main {
    print consumer.describe(variant tensor.TensorError.InvalidShape { message = "x" })
}
"#;

/// Write the three-module library plus a consuming package; return the
/// package entry path.
fn write_fixture(dir: &Path, shape_failure_arm: &str) -> std::path::PathBuf {
    let lib_root = dir.join("libhome").join("lib10");
    let lib_src = lib_root.join("src");
    fs::create_dir_all(&lib_src).expect("create lib10 src");
    fs::write(lib_root.join("faber.toml"), LIB_MANIFEST).expect("write lib10 manifest");
    fs::write(lib_src.join("shape.fab"), SHAPE_SOURCE).expect("write shape.fab");
    fs::write(lib_src.join("tensor.fab"), TENSOR_SOURCE).expect("write tensor.fab");
    fs::write(
        lib_src.join("consumer.fab"),
        consumer_source(shape_failure_arm),
    )
    .expect("write consumer.fab");
    let app = dir.join("app");
    fs::create_dir_all(&app).expect("create app");
    let entry = app.join("main.fab");
    fs::write(&entry, MAIN_SOURCE).expect("write main.fab");
    entry
}

fn error_ids(dir: &Path, shape_failure_arm: &str) -> Vec<Option<DiagnosticId>> {
    let entry = write_fixture(dir, shape_failure_arm);
    let config = Config::default().with_library_home(dir.join("libhome"));
    match analyze_package(&config, &entry, &crate::test_support::test_analysis_seams()) {
        Ok(_) => Vec::new(),
        Err(diagnostics) => diagnostics
            .iter()
            .filter(|diag| diag.is_error())
            .map(|diag| diag.diagnostic_id)
            .collect(),
    }
}

const SHARED_AND_OWN_ARM: &str = "
        case tensor.TensorError.ShapeFailure let message, inner {
            return message
        }";

const SHARED_ONLY_ARM: &str = "
        case tensor.TensorError.ShapeFailure let message {
            return message
        }";

#[test]
fn library_dependency_binds_shared_and_transitive_payload_field() {
    let dir = crate::test_support::test_temp_dir("b10-shared-and-own");
    let errors = error_ids(&dir, SHARED_AND_OWN_ARM);
    assert!(
        errors.is_empty(),
        "shared `message` + transitive `inner` must bind in a library dependency: {errors:?}"
    );
}

#[test]
fn library_dependency_rejects_shared_only_binding_arity() {
    let dir = crate::test_support::test_temp_dir("b10-shared-only");
    let errors = error_ids(&dir, SHARED_ONLY_ARM);
    assert!(
        errors.contains(&Some(DiagnosticId::VariantPatternArityMismatch)),
        "ShapeFailure binds two fields; one pattern is an arity mismatch: {errors:?}"
    );
}

#[test]
fn library_dependency_coverage_requires_transitive_payload_variant() {
    let dir = crate::test_support::test_temp_dir("b10-missing-arm");
    let errors = error_ids(&dir, "");
    assert!(
        errors.contains(&Some(DiagnosticId::MissingVariants)),
        "a match missing ShapeFailure must name the missing variant: {errors:?}"
    );
}

#[test]
fn assoc_size_reexport_requirements_are_checked_in_package_analysis() {
    let dir = crate::test_support::test_temp_dir("assoc-size-reexport");
    let lib_root = dir.join("libhome/lib10");
    let src = lib_root.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(lib_root.join("faber.toml"), LIB_MANIFEST).unwrap();
    fs::write(
        src.join("shape.fab"),
        "@ public\ninterface Shape { const size N }\n@ public\ninterface Empty { }\n@ public\nclass Boxed<size D> { const size N = D }\n@ public\nclass Fixed { const size N = 9 }\n",
    )
    .unwrap();
    fs::write(
        src.join("facade.fab"),
        "import from \"lib10:shape\" public let shape\n",
    )
    .unwrap();
    fs::write(
        src.join("outer.fab"),
        "import from \"lib10:facade\" public let facade\n",
    )
    .unwrap();
    let resolver = LibraryResolver::new(dir.join("libhome"));
    let import = crate::LibraryImportBinding {
        binding: "facade".to_owned(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Private,
        import_span: radix_module::lexer::Span::default(),
        module: resolver.resolve("lib10:facade").unwrap().unwrap(),
    };
    let mut cache =
        LibraryInterfaceCache::default().with_locale_loader(crate::test_support::test_locale_pack);
    let exported = library_cached_file_interface(&import, &resolver, &mut cache).unwrap();
    assert_eq!(
        exported.assoc_size_requirements.get("shape.Shape"),
        Some(&vec!["N".to_owned()])
    );
    assert_eq!(
        exported.assoc_size_requirements.get("shape.Empty"),
        Some(&vec![])
    );
    assert_eq!(
        exported.assoc_size_supplies.get("shape.Boxed"),
        Some(&vec![
            radix_module::file_interface::InterfaceAssocSizeSupplyRow {
                name: "N".into(),
                supply: radix_module::file_interface::InterfaceAssocSizeSupply::ParamRef(
                    "D".into()
                )
            }
        ])
    );
    assert_eq!(
        exported.assoc_size_supplies.get("shape.Fixed"),
        Some(&vec![
            radix_module::file_interface::InterfaceAssocSizeSupplyRow {
                name: "N".into(),
                supply: radix_module::file_interface::InterfaceAssocSizeSupply::Literal(9),
            }
        ])
    );
    let outer = crate::LibraryImportBinding {
        binding: "outer".to_owned(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Private,
        import_span: radix_module::lexer::Span::default(),
        module: resolver.resolve("lib10:outer").unwrap().unwrap(),
    };
    let exported = library_cached_file_interface(&outer, &resolver, &mut cache).unwrap();
    assert_eq!(
        exported.assoc_size_supplies.get("facade.shape.Boxed"),
        Some(&vec![
            radix_module::file_interface::InterfaceAssocSizeSupplyRow {
                name: "N".into(),
                supply: radix_module::file_interface::InterfaceAssocSizeSupply::ParamRef(
                    "D".into()
                ),
            }
        ])
    );
    let app = dir.join("app");
    fs::create_dir_all(&app).unwrap();
    let entry = app.join("main.fab");
    let config = Config::default().with_library_home(dir.join("libhome"));
    for (field, expected) in [("const size N = 4", false), ("const signed N = 4", true)] {
        fs::write(&entry, format!("+++\nlocale = \"en\"\n+++\nimport from \"lib10:shape\" let {{ Shape, Empty }}\nclass EmptyImpl implements Empty {{ }}\nclass Boxed implements Shape {{ {field} }}\nmain {{ print 42 }}\n")).unwrap();
        let result = analyze_package(&config, &entry, &crate::test_support::test_analysis_seams());
        match (result, expected) {
            (Ok(_), false) => (),
            (Err(diags), true) => assert_eq!(
                diags
                    .iter()
                    .filter(|d| d.diagnostic_id == Some(DiagnosticId::ImplementsMissingAssocSize))
                    .count(),
                1,
                "{diags:?}"
            ),
            (Err(diags), false) => panic!("{diags:?}"),
            (Ok(_), true) => panic!("ordinary const must not satisfy imported size"),
        }
    }
}

#[test]
fn assoc_size_relative_import_corpus_analysis() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/contract-bound/interface-assoc-size-imported-supply-accepted");
    for name in ["forma.fab", "main.fab"] {
        let entry = dir.join(name);
        if let Err(diags) = analyze_package(
            &Config::default(),
            &entry,
            &crate::test_support::test_analysis_seams(),
        ) {
            panic!("{name}: {diags:?}");
        }
    }
}

#[test]
fn assoc_size_reexport_preserves_missing_and_empty_supply_metadata() {
    let dir = crate::test_support::test_temp_dir("assoc-size-availability-reexport");
    let root = dir.join("libhome/lib10");
    let src = root.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(root.join("faber.toml"), LIB_MANIFEST).unwrap();
    fs::write(src.join("shape.fab"), "@ public\nclass Boxed { }\n").unwrap();
    fs::write(src.join("other.fab"), "@ public\nclass Boxed { }\n").unwrap();
    fs::write(
        src.join("facade.fab"),
        "import from \"lib10:shape\" public let shape\nimport from \"lib10:other\" let other\n",
    )
    .unwrap();
    let resolver = LibraryResolver::new(dir.join("libhome"));
    let binding = |module: &str| crate::LibraryImportBinding {
        binding: module.into(),
        selective: false,
        visibility: radix_module::syntax::Visibility::Private,
        import_span: radix_module::lexer::Span::default(),
        module: resolver
            .resolve(&format!("lib10:{module}"))
            .unwrap()
            .unwrap(),
    };
    for state in ["empty", "missing", "conflicting"] {
        let mut cache = LibraryInterfaceCache::default()
            .with_locale_loader(crate::test_support::test_locale_pack);
        let child = binding("shape");
        library_cached_file_interface(&child, &resolver, &mut cache).unwrap();
        let other = binding("other");
        library_cached_file_interface(&other, &resolver, &mut cache).unwrap();
        let key = library_identity_key(&library_identity(&child.module));
        let snapshot = cache
            .entries
            .get_mut(&key)
            .unwrap()
            .file_interface
            .as_mut()
            .unwrap();
        if state == "conflicting" {
            let mut conflicting = snapshot.clone();
            conflicting.assoc_size_supplies.insert(
                "Boxed".into(),
                vec![radix_module::file_interface::InterfaceAssocSizeSupplyRow {
                    name: "N".into(),
                    supply: radix_module::file_interface::InterfaceAssocSizeSupply::Literal(1),
                }],
            );
            let other_key = library_identity_key(&library_identity(&other.module));
            cache.entries.get_mut(&other_key).unwrap().file_interface = Some(conflicting);
        }
        if state == "missing" {
            cache
                .entries
                .get_mut(&key)
                .unwrap()
                .file_interface
                .as_mut()
                .unwrap()
                .assoc_size_supplies
                .remove("Boxed");
        }
        let exported =
            library_cached_file_interface(&binding("facade"), &resolver, &mut cache).unwrap();
        assert_eq!(
            exported.assoc_size_supplies.get("shape.Boxed"),
            (state == "empty").then_some(&vec![])
        );
        let mut downstream = radix_module::semantic::Resolver::new();
        let mut interner = radix_module::lexer::Interner::new();
        let mut types = radix_module::semantic::TypeTable::new();
        downstream
            .set_file_interfaces_from_snapshots(
                &std::collections::BTreeMap::from([("facade".into(), exported)]),
                &mut interner,
                &mut types,
            )
            .unwrap();
        let namespace = interner.intern("facade");
        let member = interner.intern("shape.Boxed");
        let owner = downstream
            .namespace_file_struct_def(namespace, member)
            .unwrap();
        assert_eq!(
            downstream.snapshot_assoc_size_supplies(owner, &interner),
            (state == "empty").then_some(vec![])
        );
    }
}
