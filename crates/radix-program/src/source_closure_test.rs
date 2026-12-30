//! Real-pipeline coverage for the resolved source-closure inventory (#1874):
//! nested, aliased, repeated, and template imports recorded by
//! `build_module_graph` during package analysis, an untouched broken
//! archive sibling, and preserved missing-import diagnostics.

use super::*;
use crate::test_support::{test_analysis_seams, test_temp_dir};
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

fn node_paths(program: &AnalyzedProgram) -> BTreeSet<PathBuf> {
    program
        .nodes
        .values()
        .map(|node| node.path.clone())
        .collect()
}

fn edge_set(program: &AnalyzedProgram) -> BTreeSet<SourceClosureEdge> {
    program.imports.source_closure().edges().clone()
}

fn assert_sorted_and_stable(program: &AnalyzedProgram) {
    let inventory = program.imports.source_closure();
    let iterated: Vec<&SourceClosureEdge> = inventory.edges().iter().collect();
    let mut sorted = iterated.clone();
    sorted.sort();
    assert_eq!(iterated, sorted, "inventory edges must iterate sorted");
    let roots: Vec<&PathBuf> = inventory.roots().iter().collect();
    let mut sorted_roots = roots.clone();
    sorted_roots.sort();
    assert_eq!(roots, sorted_roots, "inventory roots must iterate sorted");
}

#[test]
fn explicit_file_source_closure_records_nested_alias_and_repeated_edges() {
    let dir = test_temp_dir("source-closure-explicit");
    let root = dir.path();
    let entry = root.join("main.fab");
    let direct = root.join("direct.fab");
    let transitive = root.join("transitive.fab");
    let archive = root.join("archive.fab");
    fs::write(
        &entry,
        "import from \"./direct\" direct\n\
         import from \"./transitive\" transitive as leaf\n\n\
         main {\n  print direct.value()\n  print leaf.value()\n}\n",
    )
    .unwrap();
    fs::write(
        &direct,
        "import from \"./transitive\" transitive\n\
         @ public\nfn value() → i32 { return transitive.value() + 1 }\n",
    )
    .unwrap();
    fs::write(&transitive, "@ public\nfn value() → i32 { return 2 }\n").unwrap();
    fs::write(&archive, "fn broken( {\n").unwrap();

    let program = analyze_package(&Config::default(), &entry, &test_analysis_seams())
        .expect("explicit-file package analyzes despite broken archive sibling");

    let inventory = program.imports.source_closure();
    let expected_roots = BTreeSet::from([entry.clone(), direct.clone(), transitive.clone()]);
    assert_eq!(inventory.roots(), &expected_roots);
    assert_eq!(&node_paths(&program), &expected_roots);
    assert_eq!(inventory.local_inputs(), expected_roots);
    assert_eq!(inventory.inputs(), expected_roots);

    // The untouched archive is neither loaded nor inventoried, and its
    // bytes are exactly what the fixture wrote.
    assert!(!inventory.inputs().contains(&archive));
    assert_eq!(fs::read_to_string(&archive).unwrap(), "fn broken( {\n");

    let expected_edges = BTreeSet::from([
        SourceClosureEdge::local(entry.clone(), "direct".to_owned(), direct.clone()),
        SourceClosureEdge::local(entry.clone(), "leaf".to_owned(), transitive.clone()),
        SourceClosureEdge::local(direct.clone(), "transitive".to_owned(), transitive.clone()),
    ]);
    assert_eq!(edge_set(&program), expected_edges);
    assert_sorted_and_stable(&program);

    // A second analysis yields the identical inventory.
    let again = analyze_package(&Config::default(), &entry, &test_analysis_seams())
        .expect("re-analysis succeeds");
    assert_eq!(again.imports.source_closure(), inventory);
}

#[test]
fn manifest_source_closure_records_template_alias() {
    let dir = test_temp_dir("source-closure-manifest");
    let root = dir.path();
    let source = root.join("src");
    fs::create_dir_all(&source).unwrap();
    fs::create_dir_all(root.join("templates")).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"sample\"\nversion = \"0.1.0\"\n\n\
         [locale]\nlocale = \"en\"\n\n\
         [paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n\
         [paths.templates]\nshared = \"templates\"\n",
    )
    .unwrap();

    let entry = source.join("main.fab");
    let direct = source.join("direct.fab");
    let transitive = source.join("transitive.fab");
    let util = root.join("templates").join("util.fab");
    let archive = source.join("archive.fab");
    fs::write(
        &entry,
        "import from \"./direct\" direct\n\
         import from \"§shared/util\" util\n\n\
         main {\n  print direct.value()\n  print util.tag()\n}\n",
    )
    .unwrap();
    fs::write(
        &direct,
        "import from \"./transitive\" transitive\n\
         @ public\nfn value() → i32 { return transitive.value() + 1 }\n",
    )
    .unwrap();
    fs::write(&transitive, "@ public\nfn value() → i32 { return 2 }\n").unwrap();
    fs::write(&util, "@ public\nfn tag() → string { return \"ok\" }\n").unwrap();
    fs::write(&archive, "fn broken( {\n").unwrap();

    let config = Config::default().with_dev_locale_root();
    let program = analyze_package(&config, &entry, &test_analysis_seams())
        .expect("manifest package analyzes despite broken archive sibling");

    let inventory = program.imports.source_closure();
    let expected_roots = BTreeSet::from([
        entry.clone(),
        direct.clone(),
        transitive.clone(),
        util.clone(),
    ]);
    assert_eq!(inventory.roots(), &expected_roots);
    assert_eq!(&node_paths(&program), &expected_roots);
    assert_eq!(inventory.local_inputs(), expected_roots);
    assert!(!inventory.inputs().contains(&archive));
    assert_eq!(fs::read_to_string(&archive).unwrap(), "fn broken( {\n");

    let expected_edges = BTreeSet::from([
        SourceClosureEdge::local(entry.clone(), "direct".to_owned(), direct.clone()),
        SourceClosureEdge::local(direct.clone(), "transitive".to_owned(), transitive.clone()),
        SourceClosureEdge::template(
            entry.clone(),
            "util".to_owned(),
            "shared".to_owned(),
            util.clone(),
        ),
    ]);
    assert_eq!(edge_set(&program), expected_edges);
    assert_sorted_and_stable(&program);
}

#[test]
fn missing_import_still_errors() {
    let dir = test_temp_dir("source-closure-missing");
    let entry = dir.path().join("main.fab");
    fs::write(
        &entry,
        "import from \"./missing\" missing\n\nmain {\n  print missing.value()\n}\n",
    )
    .unwrap();

    let Err(diagnostics) = analyze_package(&Config::default(), &entry, &test_analysis_seams())
    else {
        panic!("missing import must remain an analysis error");
    };
    assert!(
        diagnostics.iter().any(|diagnostic| diagnostic.is_error()),
        "expected an error diagnostic for the missing import, got {diagnostics:?}"
    );
}

#[test]
fn implicit_test_section_source_closure_is_deterministic() {
    let dir = test_temp_dir("source-closure-implicit-test");
    let root = dir.path();
    let src = root.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(
        root.join("faber.toml"),
        "[package]\nname = \"implicit\"\nversion = \"0.1.0\"\n\n\
         [library]\nprovider = \"implicit\"\n\n\
         [locale]\nlocale = \"en\"\n\n\
         [build]\nkind = \"lib\"\ntargets = [\"clif\"]\n\n\
         [paths]\nsource = \"src\"\n",
    )
    .unwrap();
    let unit = src.join("calc.fab");
    let companion = crate::test_sections::test_section_unit_path(&unit);
    fs::write(
        &unit,
        "@ public\nfn bump(signed n) → signed { return n + 1 }\n\n\
         +++ faber test\n\
         describe \"calc\" {\n\
           test \"bumps\" {\n\
             assert bump(1) ≡ 2\n\
           }\n\
         }\n",
    )
    .unwrap();

    let config = Config::default().with_dev_locale_root();
    let seams = test_analysis_seams();
    let (program, _) =
        analyze_package_for_tests_retaining_library_cache(&config, root, None, &seams)
            .expect("test-mode package analyzes");

    let expected_roots = BTreeSet::from([unit.clone(), companion.clone()]);
    let inventory = program.imports.source_closure();
    assert_eq!(inventory.roots(), &expected_roots);
    assert_eq!(&node_paths(&program), &expected_roots);
    assert_eq!(inventory.local_inputs(), expected_roots);
    assert_eq!(inventory.inputs(), expected_roots);
    assert_eq!(
        edge_set(&program),
        BTreeSet::from([SourceClosureEdge::local(
            companion,
            "./calc".to_owned(),
            unit,
        )])
    );
    assert_sorted_and_stable(&program);

    let (again, _) = analyze_package_for_tests_retaining_library_cache(&config, root, None, &seams)
        .expect("re-analysis succeeds");
    assert_eq!(again.imports.source_closure(), inventory);
}
