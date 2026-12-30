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
    use std::path::PathBuf;

    let roots = [
        PathBuf::from("/pkg/main.fab"),
        PathBuf::from("/pkg/direct.fab"),
        PathBuf::from("/pkg/transitive.fab"),
    ];
    let edges = [
        SourceClosureEdge::local(roots[0].clone(), "direct".to_owned(), roots[1].clone()),
        SourceClosureEdge::local(roots[1].clone(), "transitive".to_owned(), roots[2].clone()),
        SourceClosureEdge::library(
            roots[0].clone(),
            "math".to_owned(),
            PathBuf::from("/libs/norma/math.fab"),
        ),
    ];

    let mut forward = ModuleGraph::default();
    for root in &roots {
        forward.record_source_root(root.clone());
    }
    for edge in &edges {
        forward.record_source_edge(edge.clone());
        // Repeated edges deduplicate.
        forward.record_source_edge(edge.clone());
    }

    let mut reversed = ModuleGraph::default();
    for root in roots.iter().rev() {
        reversed.record_source_root(root.clone());
    }
    for edge in edges.iter().rev() {
        reversed.record_source_edge(edge.clone());
    }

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
    assert_eq!(inventory.roots().len(), 3);
    // Library targets are inputs but not local inputs.
    assert!(
        inventory
            .inputs()
            .contains(&PathBuf::from("/libs/norma/math.fab"))
    );
    assert!(
        !inventory
            .local_inputs()
            .contains(&PathBuf::from("/libs/norma/math.fab"))
    );
    assert_eq!(inventory.local_inputs().len(), 3);
}

#[test]
fn source_closure_distinguishes_binding_alias_and_template_alias() {
    use std::path::PathBuf;

    let importer = PathBuf::from("/pkg/main.fab");
    let target = PathBuf::from("/pkg/sample.fab");
    let templated = PathBuf::from("/pkg/templates/util.fab");

    let mut graph = ModuleGraph::default();
    graph.record_source_root(importer.clone());
    // Same target under two different local bindings stays distinct.
    graph.record_source_edge(SourceClosureEdge::local(
        importer.clone(),
        "sample".to_owned(),
        target.clone(),
    ));
    graph.record_source_edge(SourceClosureEdge::local(
        importer.clone(),
        "sys".to_owned(),
        target.clone(),
    ));
    // Same binding/target through different template aliases stays distinct,
    // and a template edge never collapses into a plain local edge.
    graph.record_source_edge(SourceClosureEdge::template(
        importer.clone(),
        "util".to_owned(),
        "shared".to_owned(),
        templated.clone(),
    ));
    graph.record_source_edge(SourceClosureEdge::template(
        importer.clone(),
        "util".to_owned(),
        "other".to_owned(),
        templated.clone(),
    ));
    graph.record_source_edge(SourceClosureEdge::local(
        importer.clone(),
        "util".to_owned(),
        templated.clone(),
    ));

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
}

#[test]
fn wide_import_graphs_preserve_order_at_n_and_2n() {
    let n = 512;
    assert_local_order_and_dedup(n);
    assert_local_order_and_dedup(n * 2);
    assert_library_order_and_dedup(n);
    assert_library_order_and_dedup(n * 2);
}
