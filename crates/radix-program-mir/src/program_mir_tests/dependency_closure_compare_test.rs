//! Comparison tests between the dependency closure query and
//! `collect_package_synthetic_references`, plus non-mutating diagnostics checks (#3571).

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use radix_module::driver::Config;
use radix_module::hir::HirItemKind;
use radix_semantic::dependency_facts::DependencyOwner;

use crate::analyze::{analyze_package, analyze_package_retaining_library_cache};
use crate::dependency_closure::*;
use crate::link::link_and_rewrite_for_synthetic_compare;
use crate::lower::collect_package_synthetic_references;
use crate::test_support::{test_analysis_seams, test_temp_dir};

fn write_lib_and_app(dir: &Path, main_source: &str) {
    let lib = dir.join("libhome").join("mathlib");
    let app = dir.join("app");
    fs::create_dir_all(lib.join("src")).expect("mkdir lib src");
    fs::create_dir_all(app.join("src")).expect("mkdir app src");

    fs::write(
        lib.join("faber.toml"),
        "[package]\nname = \"mathlib\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[library]\nprovider = \"mathlib\"\n\n[paths]\nsource = \"src\"\n\n[build]\nkind = \"lib\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write lib manifest");
    fs::write(
        lib.join("src/ops.fab"),
        r#"
@ public
fn used_fn() → signed {
    return 1
}

@ public
fn unused_lib_fn() → signed {
    return 2
}
"#,
    )
    .expect("write ops.fab");

    let lib_display = lib.display();
    fs::write(
        app.join("faber.toml"),
        "[package]\nname = \"app\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[dependencies]\nmathlib = \"1.0.0\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write app manifest");
    fs::write(
        app.join("faber.lock"),
        format!(
            "[[package]]\nname = \"mathlib\"\nversion = \"1.0.0\"\nsource = \"path:{lib_display}\"\npackage_root = \"{lib_display}\"\nkind = \"source\"\ntarget_language = \"\"\ntarget_triple = \"\"\ntarget_manifest = \"\"\ninterface_root = \"{lib_display}/src\"\nartifact = \"\"\ncrate = \"\"\nrustc = \"\"\n"
        ),
    )
    .expect("write lock");
    fs::write(app.join("src/main.fab"), main_source).expect("write main.fab");
}

#[test]
fn closure_excludes_synthetic_references_coming_only_from_unused_bodies() {
    let dir = test_temp_dir("dep-closure-compare-synth");
    write_lib_and_app(
        dir.path(),
        r#"
import from "mathlib:ops" ops

fn dead_caller() → signed {
    return ops.unused_lib_fn()
}

main {
    let signed x ← ops.used_fn()
    print x
}
"#,
    );

    let config = Config::default().with_library_home(dir.path().join("libhome"));
    let entry = dir.path().join("app/src/main.fab");
    let (mut package, mut cache) =
        analyze_package_retaining_library_cache(&config, &entry, &test_analysis_seams())
            .expect("analyze");

    // 1. Run our strictly non-mutating closure query on the original analyzed package.
    let closure = compute_package_dependency_closure(&package, &ClosureRootSelection::for_entry());
    let (entry_mod_id, entry_node) = package
        .nodes
        .iter()
        .find(|(_, node)| node.is_entry)
        .expect("entry node");
    let dead_caller_def = entry_node
        .analysis
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(func)
                if entry_node.analysis.interner.resolve(func.name) == "dead_caller" =>
            {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("dead_caller present");
    let dead_caller_key = ClosureOwnerKey::new(
        entry_mod_id.clone(),
        DependencyOwner::Function(dead_caller_def),
    );

    assert!(
        !closure.is_runtime_reachable(&dead_caller_key),
        "unused function `dead_caller` must not be reachable from entry; chain={:?}; uncertainties={:?}",
        closure.reason_chain_for(&ClosureNode::Owner(dead_caller_key.clone())),
        closure.uncertainties
    );
    let closure_external_symbols: BTreeSet<String> = closure
        .external_targets
        .iter()
        .filter_map(|(_, sym)| sym.clone())
        .collect();
    assert!(
        closure_external_symbols.contains("used_fn"),
        "entry closure must retain `used_fn`, got {closure_external_symbols:?}"
    );
    assert!(
        !closure_external_symbols.contains("unused_lib_fn"),
        "entry closure must NOT retain `unused_lib_fn` referenced only from `dead_caller`, got {closure_external_symbols:?}"
    );

    // 2. Now mirror `lower_package_units` synthetic rewriting and run `collect_package_synthetic_references`.
    let by_member =
        link_and_rewrite_for_synthetic_compare(&mut package, &mut cache).expect("link and rewrite");
    let used_synth = *by_member.get("used_fn").expect("synthetic def for used_fn");
    let unused_synth = *by_member
        .get("unused_lib_fn")
        .expect("synthetic def for unused_lib_fn");

    let synthetic_refs = collect_package_synthetic_references(&package);
    assert!(
        synthetic_refs.contains(&used_synth),
        "synthetic scan must contain `used_fn`"
    );
    assert!(
        synthetic_refs.contains(&unused_synth),
        "synthetic scan overapproximates all bodies and must contain `unused_lib_fn` from `dead_caller`"
    );
}

#[test]
fn invalid_unused_body_still_diagnoses_identically() {
    let dir = test_temp_dir("dep-closure-invalid-unused");
    let src = dir.path().join("src");
    fs::create_dir_all(&src).expect("mkdir src");
    fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"invalid_unused\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[build]\nkind = \"bin\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    fs::write(
        src.join("main.fab"),
        r#"
fn broken_unused() → signed {
    return "not a number"
}

main {
    print 42
}
"#,
    )
    .expect("write main.fab");

    let config = Config::default();
    let result = analyze_package(&config, &src.join("main.fab"), &test_analysis_seams());
    let diagnostics = result
        .err()
        .expect("invalid unused body must still fail analysis");
    assert!(
        diagnostics.iter().any(|d| d.is_error()),
        "expected error diagnostic for invalid unused body, got {diagnostics:?}"
    );
}
