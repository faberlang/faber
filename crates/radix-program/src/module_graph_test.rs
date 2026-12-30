use super::*;
use crate::artifact_plan::PackageId;
use radix_module::lexer::Span;
use radix_module::syntax::Visibility;

fn module_id(name: &str) -> ModuleId {
    ModuleId {
        package: PackageId {
            name: "pkg".to_owned(),
            version: None,
        },
        segments: vec![name.to_owned()],
    }
}

fn lib_binding(
    binding: &str,
    package: &str,
    segment: &str,
    selective: bool,
    visibility: Visibility,
    span_start: u32,
) -> LibraryImportBinding {
    LibraryImportBinding {
        binding: binding.to_owned(),
        selective,
        visibility,
        import_span: Span::new(span_start, span_start + 1),
        module: ResolvedLibraryModule::new(
            package,
            vec![segment.to_owned()],
            format!("{package}/{segment}.fab"),
        ),
    }
}

fn assert_local_order_and_dedup(count: usize) {
    let mut graph = ModuleGraph::default();
    let importer = module_id("root");
    let mut expected = Vec::with_capacity(count);

    for i in 0..count {
        let binding = format!("b_{i}");
        let target = module_id(&format!("m_{i}"));
        graph.insert_local(importer.clone(), binding.clone(), target.clone());
        expected.push((binding, target));
    }

    // Re-insert every edge in reverse order; order and length must stay unchanged.
    for (binding, target) in expected.iter().rev() {
        graph.insert_local(importer.clone(), binding.clone(), target.clone());
    }

    let actual = graph.local_edges(&importer);
    assert_eq!(actual.len(), count);
    assert_eq!(actual, expected.as_slice());

    let seen_len = graph
        .local
        .get(&importer)
        .map_or(0, |entry| entry.seen.len());
    assert_eq!(seen_len, count);
}

fn assert_library_order_and_dedup(count: usize) {
    let mut graph = ModuleGraph::default();
    let importer = module_id("root");

    for i in 0..count {
        let span_start = u32::try_from(i * 10).expect("span fits in u32");
        graph.insert_library(
            importer.clone(),
            lib_binding(
                &format!("lib_{i}"),
                "norma",
                &format!("m_{i}"),
                false,
                Visibility::Public,
                span_start,
            ),
        );
    }

    // Re-insert with different metadata; first record must win in original position.
    for i in (0..count).rev() {
        let span_start = u32::try_from(90_000 + i).expect("span fits in u32");
        graph.insert_library(
            importer.clone(),
            lib_binding(
                &format!("lib_{i}"),
                "norma",
                &format!("m_{i}"),
                true,
                Visibility::Private,
                span_start,
            ),
        );
    }

    let entry = graph.library.get(&importer).expect("library entry");
    assert_eq!(entry.edges.len(), count);
    assert_eq!(entry.seen.len(), count);
    for (i, edge) in entry.edges.iter().enumerate() {
        let span_start = u32::try_from(i * 10).expect("span fits in u32");
        assert_eq!(edge.binding, format!("lib_{i}"));
        assert_eq!(edge.module.module_path, vec![format!("m_{i}")]);
        assert!(!edge.selective);
        assert_eq!(edge.visibility, Visibility::Public);
        assert_eq!(edge.import_span, Span::new(span_start, span_start + 1));
    }
}

#[test]
fn local_edges_dedup_preserve_order_and_closure() {
    let mut graph = ModuleGraph::default();
    let root = module_id("root");
    let other = module_id("other");
    let a = module_id("a");
    let b = module_id("b");
    let c = module_id("c");

    graph.insert_local(root.clone(), "same".to_owned(), a.clone());
    graph.insert_local(root.clone(), "same".to_owned(), b.clone());
    graph.insert_local(root.clone(), "same".to_owned(), a.clone());
    graph.insert_local(root.clone(), "alias".to_owned(), a.clone());
    graph.insert_local(other.clone(), "same".to_owned(), c.clone());
    graph.insert_local(a.clone(), "to_b".to_owned(), b.clone());
    graph.insert_local(b.clone(), "cycle".to_owned(), root.clone());

    assert_eq!(
        graph.local_edges(&root),
        &[
            ("same".to_owned(), a.clone()),
            ("same".to_owned(), b.clone()),
            ("alias".to_owned(), a.clone()),
        ]
    );
    assert_eq!(
        graph.local_successors(&root).collect::<Vec<_>>(),
        vec![&a, &b, &a]
    );
    assert_eq!(graph.local_edges(&module_id("missing")), &[]);
    assert_eq!(graph.local_edges(&other), &[("same".to_owned(), c.clone())]);

    let unknown = module_id("unknown");
    let closure = graph.local_closure([&root, &unknown, &root]);
    assert_eq!(
        closure.into_iter().collect::<Vec<_>>(),
        vec![a, b, root, unknown]
    );
}

#[test]
fn library_edges_retain_first_record_and_distinguish_keys() {
    let mut graph = ModuleGraph::default();
    let root = module_id("root");
    let other = module_id("other");

    graph.insert_library(
        root.clone(),
        lib_binding("math", "norma", "math", false, Visibility::Public, 5),
    );
    // Same (binding, module) with changed visibility, span, and selective flag.
    graph.insert_library(
        root.clone(),
        lib_binding("math", "norma", "math", true, Visibility::Private, 99),
    );
    // Same binding, different module path.
    graph.insert_library(
        root.clone(),
        lib_binding("math", "norma", "math_v2", false, Visibility::Private, 20),
    );
    // Same module path, different binding.
    graph.insert_library(
        root.clone(),
        lib_binding("calc", "norma", "math", true, Visibility::Private, 30),
    );
    // Same binding and module_path, different import_provider.
    let mut aliased = lib_binding("math", "norma", "math", false, Visibility::Public, 40);
    aliased.module.import_provider = "n".to_owned();
    graph.insert_library(root.clone(), aliased);
    // Same binding and module under a different importer.
    graph.insert_library(
        other.clone(),
        lib_binding("math", "norma", "math", true, Visibility::Private, 50),
    );

    let root_edges = &graph.library.get(&root).expect("root library edges").edges;
    assert_eq!(root_edges.len(), 4);
    assert_eq!(root_edges[0].binding, "math");
    assert_eq!(root_edges[0].module.module_path, vec!["math"]);
    assert_eq!(root_edges[0].module.import_provider, "norma");
    assert!(!root_edges[0].selective);
    assert_eq!(root_edges[0].visibility, Visibility::Public);
    assert_eq!(root_edges[0].import_span, Span::new(5, 6));

    assert_eq!(root_edges[1].binding, "math");
    assert_eq!(root_edges[1].module.module_path, vec!["math_v2"]);
    assert_eq!(root_edges[2].binding, "calc");
    assert_eq!(root_edges[2].module.module_path, vec!["math"]);
    assert_eq!(root_edges[3].module.import_provider, "n");

    let other_edges = &graph
        .library
        .get(&other)
        .expect("other library edges")
        .edges;
    assert_eq!(other_edges.len(), 1);
    assert!(other_edges[0].selective);
    assert_eq!(other_edges[0].visibility, Visibility::Private);
    assert_eq!(other_edges[0].import_span, Span::new(50, 51));
}

#[test]
fn source_closure_inventory_is_order_independent_and_deduplicated() {
    let main_path = PathBuf::from("/pkg/main.fab");
    let direct_path = PathBuf::from("/pkg/direct.fab");
    let transitive_path = PathBuf::from("/pkg/transitive.fab");
    let math_path = PathBuf::from("/libs/norma/math.fab");
    let roots = [
        main_path.clone(),
        direct_path.clone(),
        transitive_path.clone(),
    ];
    let path_to_id = BTreeMap::from([
        (main_path.clone(), module_id("main")),
        (direct_path.clone(), module_id("direct")),
        (transitive_path.clone(), module_id("transitive")),
    ]);
    let edges = [
        SourceClosureEdge::local(main_path.clone(), "direct".to_owned(), direct_path.clone()),
        SourceClosureEdge::local(
            direct_path.clone(),
            "transitive".to_owned(),
            transitive_path.clone(),
        ),
        SourceClosureEdge::library(main_path.clone(), "math".to_owned(), math_path.clone()),
    ];
    let math_binding = LibraryImportBinding {
        binding: "math".to_owned(),
        selective: false,
        visibility: Visibility::Public,
        import_span: Span::new(10, 11),
        module: ResolvedLibraryModule::new(
            "norma",
            vec!["math".to_owned()],
            math_path.display().to_string(),
        ),
    };

    let build = |order: &[usize]| {
        let mut builder = ModuleGraphBuilder::new(&path_to_id);
        let registered: BTreeMap<PathBuf, SourceRoot> = if order[0] == 0 {
            roots
                .iter()
                .map(|root| (root.clone(), builder.record_root(root).expect("mapped")))
                .collect()
        } else {
            roots
                .iter()
                .rev()
                .map(|root| (root.clone(), builder.record_root(root).expect("mapped")))
                .collect()
        };
        for &idx in order {
            match idx {
                0 => {
                    builder.insert_local(
                        &registered[&main_path],
                        "direct".to_owned(),
                        direct_path.clone(),
                    );
                    // Repeated edges deduplicate in both graph and inventory.
                    builder.insert_local(
                        &registered[&main_path],
                        "direct".to_owned(),
                        direct_path.clone(),
                    );
                }
                1 => {
                    builder.insert_local(
                        &registered[&direct_path],
                        "transitive".to_owned(),
                        transitive_path.clone(),
                    );
                    builder.insert_local(
                        &registered[&direct_path],
                        "transitive".to_owned(),
                        transitive_path.clone(),
                    );
                }
                2 => {
                    builder.insert_library(
                        &registered[&main_path],
                        "math".to_owned(),
                        math_path.clone(),
                        Some(math_binding.clone()),
                    );
                    builder.insert_library(
                        &registered[&main_path],
                        "math".to_owned(),
                        math_path.clone(),
                        Some(math_binding.clone()),
                    );
                }
                _ => unreachable!(),
            }
        }
        builder.finish()
    };

    let forward = build(&[0, 1, 2]);
    let reversed = build(&[2, 1, 0]);

    assert_eq!(
        forward.source_closure(),
        reversed.source_closure(),
        "inventory must not depend on insertion/discovery order"
    );
    let inventory = forward.source_closure();
    assert_eq!(inventory.edges().len(), edges.len());
    let mut sorted = edges.to_vec();
    sorted.sort();
    assert_eq!(
        inventory.edges().iter().cloned().collect::<Vec<_>>(),
        sorted,
        "edges iterate in sorted order"
    );
    let expected_roots = BTreeSet::from(roots);
    assert_eq!(inventory.roots(), &expected_roots);
    let mut expected_inputs = expected_roots.clone();
    expected_inputs.insert(math_path.clone());
    assert_eq!(inventory.inputs(), expected_inputs);
    assert_eq!(inventory.local_inputs(), expected_roots);
    // Library targets are inputs but not local inputs.
    assert!(inventory.inputs().contains(&math_path));
    assert!(!inventory.local_inputs().contains(&math_path));

    // Bound graph edges remain deduplicated and match the inserted edges.
    assert_eq!(
        forward.local_edges(&module_id("main")),
        &[("direct".to_owned(), module_id("direct"))]
    );
    assert_eq!(
        forward.local_edges(&module_id("direct")),
        &[("transitive".to_owned(), module_id("transitive"))]
    );
    assert_eq!(
        forward
            .library
            .get(&module_id("main"))
            .expect("main library edges")
            .edges
            .len(),
        1
    );
}

#[test]
fn source_closure_distinguishes_binding_alias_and_template_alias() {
    let importer = PathBuf::from("/pkg/main.fab");
    let target = PathBuf::from("/pkg/sample.fab");
    let templated = PathBuf::from("/pkg/templates/util.fab");
    let path_to_id = BTreeMap::from([
        (importer.clone(), module_id("main")),
        (target.clone(), module_id("sample")),
        (templated.clone(), module_id("util")),
    ]);

    let mut builder = ModuleGraphBuilder::new(&path_to_id);
    let root = builder.record_root(&importer).expect("mapped importer");
    // Same target under two different local bindings stays distinct.
    builder.insert_local(&root, "sample".to_owned(), target.clone());
    builder.insert_local(&root, "sys".to_owned(), target.clone());
    // Same binding/target through different template aliases stays distinct,
    // and a template edge never collapses into a plain local edge.
    builder.insert_template(
        &root,
        "util".to_owned(),
        "shared".to_owned(),
        templated.clone(),
    );
    builder.insert_template(
        &root,
        "util".to_owned(),
        "other".to_owned(),
        templated.clone(),
    );
    builder.insert_local(&root, "util".to_owned(), templated.clone());
    let graph = builder.finish();

    let edges = graph.source_closure().edges();
    assert_eq!(edges.len(), 5);
    let aliases: Vec<Option<&str>> = edges
        .iter()
        .filter(|edge| edge.kind == SourceClosureEdgeKind::Template)
        .map(|edge| edge.template_alias.as_deref())
        .collect();
    assert_eq!(aliases, vec![Some("other"), Some("shared")]);
    assert!(
        edges
            .iter()
            .filter(|edge| edge.kind == SourceClosureEdgeKind::Local)
            .all(|edge| edge.template_alias.is_none())
    );
    // Ordered edge index preserves first occurrence and deduplicates identical
    // `(binding, ModuleId)` pairs across template/local insertions.
    assert_eq!(
        graph.local_edges(&module_id("main")),
        &[
            ("sample".to_owned(), module_id("sample")),
            ("sys".to_owned(), module_id("sample")),
            ("util".to_owned(), module_id("util")),
        ]
    );
}

#[test]
fn module_graph_builder_handles_unmapped_paths_and_library_none() {
    let importer = PathBuf::from("/pkg/main.fab");
    let unmapped_importer = PathBuf::from("/pkg/unmapped.fab");
    let unmapped_local = PathBuf::from("/pkg/external_local.fab");
    let unmapped_template = PathBuf::from("/pkg/templates/unmapped.fab");
    let unmapped_lib = PathBuf::from("/libs/norma/unmapped.fab");
    let expanded_lib = PathBuf::from("/libs/norma/expanded.fab");
    let path_to_id = BTreeMap::from([(importer.clone(), module_id("main"))]);

    let mut builder = ModuleGraphBuilder::new(&path_to_id);
    assert!(builder.record_root(&unmapped_importer).is_none());
    let root = builder.record_root(&importer).expect("mapped importer");

    builder.insert_local(&root, "ext".to_owned(), unmapped_local.clone());
    builder.insert_template(
        &root,
        "tmpl".to_owned(),
        "shared".to_owned(),
        unmapped_template.clone(),
    );
    builder.insert_library(&root, "unmapped".to_owned(), unmapped_lib.clone(), None);
    builder.insert_expanded_library(
        &root,
        lib_binding(
            "expanded",
            "norma",
            "expanded",
            false,
            Visibility::Public,
            42,
        )
        .with_interface_path(expanded_lib.clone()),
    );
    let graph = builder.finish();

    assert_eq!(graph.local_edges(&module_id("main")), &[]);
    let lib_edges = &graph
        .library
        .get(&module_id("main"))
        .expect("expanded library edge")
        .edges;
    assert_eq!(lib_edges.len(), 1);
    assert_eq!(lib_edges[0].binding, "expanded");

    let inventory = graph.source_closure();
    assert_eq!(inventory.roots(), &BTreeSet::from([importer.clone()]));
    assert!(!inventory.roots().contains(&unmapped_importer));
    assert_eq!(
        inventory.local_inputs(),
        BTreeSet::from([importer.clone(), unmapped_local, unmapped_template])
    );
    assert_eq!(
        inventory.inputs(),
        BTreeSet::from([
            importer,
            PathBuf::from("/pkg/external_local.fab"),
            PathBuf::from("/pkg/templates/unmapped.fab"),
            unmapped_lib,
            expanded_lib,
        ])
    );
}

#[test]
fn module_graph_builder_dedups_duplicates_keeping_first_library_record() {
    let importer = PathBuf::from("/pkg/main.fab");
    let lib_path = PathBuf::from("norma/math.fab");
    let path_to_id = BTreeMap::from([(importer.clone(), module_id("main"))]);

    let mut builder = ModuleGraphBuilder::new(&path_to_id);
    let root = builder.record_root(&importer).expect("mapped importer");
    builder.insert_library(
        &root,
        "math".to_owned(),
        lib_path.clone(),
        Some(lib_binding(
            "math",
            "norma",
            "math",
            false,
            Visibility::Public,
            7,
        )),
    );
    builder.insert_library(
        &root,
        "math".to_owned(),
        lib_path.clone(),
        Some(lib_binding(
            "math",
            "norma",
            "math",
            true,
            Visibility::Private,
            99,
        )),
    );
    let graph = builder.finish();

    let lib_edges = &graph
        .library
        .get(&module_id("main"))
        .expect("library edges")
        .edges;
    assert_eq!(lib_edges.len(), 1);
    assert!(!lib_edges[0].selective);
    assert_eq!(lib_edges[0].visibility, Visibility::Public);
    assert_eq!(lib_edges[0].import_span, Span::new(7, 8));
    assert_eq!(graph.source_closure().edges().len(), 1);
}

#[test]
fn raw_module_graph_setters_mark_source_closure_incomplete_not_empty() {
    let mut graph = ModuleGraph::default();
    assert!(graph.source_closure().is_empty());
    assert!(!graph.source_closure().is_complete());

    let empty_map = BTreeMap::new();
    let empty_built = ModuleGraphBuilder::new(&empty_map).finish();
    assert!(empty_built.source_closure().is_empty());
    assert!(empty_built.source_closure().is_complete());
    assert_ne!(graph.source_closure(), empty_built.source_closure());

    // Raw reconstruction setters preserve edge indexing without fabricating
    // source paths and mark the inventory incomplete.
    graph.insert_local(module_id("a"), "b".to_owned(), module_id("b"));
    graph.insert_library(
        module_id("a"),
        lib_binding("math", "norma", "math", false, Visibility::Public, 1),
    );
    assert_eq!(
        graph.local_edges(&module_id("a")),
        &[("b".to_owned(), module_id("b"))]
    );
    assert_eq!(
        graph
            .library
            .get(&module_id("a"))
            .expect("library edge")
            .edges
            .len(),
        1
    );
    assert!(graph.source_closure().is_empty());
    assert!(!graph.source_closure().is_complete());
    assert_ne!(graph.source_closure(), empty_built.source_closure());
}

#[test]
fn raw_setter_after_builder_invalidates_completeness() {
    let main_path = PathBuf::from("/pkg/main.fab");
    let path_to_id = BTreeMap::from([(main_path.clone(), module_id("main"))]);

    let mut local_graph = {
        let mut builder = ModuleGraphBuilder::new(&path_to_id);
        let _ = builder.record_root(&main_path).expect("main root");
        builder.finish()
    };
    assert!(local_graph.source_closure().is_complete());
    local_graph.insert_local(module_id("main"), "other".to_owned(), module_id("other"));
    assert!(!local_graph.source_closure().is_complete());
    assert_eq!(
        local_graph.source_closure().roots(),
        &BTreeSet::from([main_path.clone()])
    );

    let mut lib_graph = {
        let mut builder = ModuleGraphBuilder::new(&path_to_id);
        let _ = builder.record_root(&main_path).expect("main root");
        builder.finish()
    };
    assert!(lib_graph.source_closure().is_complete());
    lib_graph.insert_library(
        module_id("main"),
        lib_binding("math", "norma", "math", false, Visibility::Public, 1),
    );
    assert!(!lib_graph.source_closure().is_complete());
}

#[test]
fn builder_without_provenance_keeps_edge_without_synthesizing_path() {
    let main_path = PathBuf::from("/pkg/main.fab");
    let helper_path = PathBuf::from("/pkg/helper.fab");
    let path_to_id = BTreeMap::from([
        (main_path.clone(), module_id("main")),
        (helper_path.clone(), module_id("helper")),
    ]);

    let mut builder = ModuleGraphBuilder::new(&path_to_id);
    let root = builder.record_root(&main_path).expect("main root");
    builder.insert_local(&root, "helper".to_owned(), helper_path.clone());
    builder.insert_local_without_provenance(
        module_id("main"),
        "ext".to_owned(),
        module_id("provider"),
    );
    let graph = builder.finish();

    assert_eq!(
        graph.local_edges(&module_id("main")),
        &[
            ("helper".to_owned(), module_id("helper")),
            ("ext".to_owned(), module_id("provider")),
        ]
    );
    let inventory = graph.source_closure();
    assert!(!inventory.is_complete());
    assert_eq!(inventory.roots(), &BTreeSet::from([main_path.clone()]));
    assert_eq!(
        inventory.edges(),
        &BTreeSet::from([SourceClosureEdge::local(
            main_path,
            "helper".to_owned(),
            helper_path,
        )])
    );
}

trait LibraryImportBindingExt {
    fn with_interface_path(self, path: PathBuf) -> Self;
}

impl LibraryImportBindingExt for LibraryImportBinding {
    fn with_interface_path(mut self, path: PathBuf) -> Self {
        self.module.interface_path = path;
        self
    }
}

#[test]
fn wide_import_graphs_preserve_order_at_n_and_2n() {
    let n = 512;
    assert_local_order_and_dedup(n);
    assert_local_order_and_dedup(n * 2);
    assert_library_order_and_dedup(n);
    assert_library_order_and_dedup(n * 2);
}
