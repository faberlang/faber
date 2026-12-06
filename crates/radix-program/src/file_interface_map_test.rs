//! Package-level transport and specialization of a field-map template.

use crate::analyze::analyze_package;
use crate::test_support::test_analysis_seams;
use radix_module::driver::Config;
use radix_module::hir::HirItemKind;
use std::path::Path;

#[test]
fn imported_generic_map_corpus_specializes() {
    let entry = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/map-fields/imported-generic/main.fab");
    let package = analyze_package(&Config::default(), &entry, &test_analysis_seams())
        .expect("imported generic map analyzes");
    let provider = package
        .nodes
        .values()
        .find(|node| !node.is_entry)
        .expect("provider");
    assert!(
        provider
            .file_interface
            .field_walk_templates
            .get("copy")
            .is_some_and(Option::is_some)
    );
    let consumer = package
        .nodes
        .values()
        .find(|node| node.is_entry)
        .expect("consumer");
    assert!(
        consumer.analysis.hir.items.iter().any(
            |item| matches!(&item.kind, HirItemKind::Function(func) if func.field_walk_instance)
        )
    );
}

#[test]
fn selective_map_calls_retarget_each_checked_step() {
    use radix_module::hir::visit::{HirVisitor, walk_expr};
    use radix_module::hir::{HirExpression, HirExpressionKind};
    use std::collections::HashSet;

    let entry = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/map-fields/selective-nested/main.fab");
    let package = analyze_package(&Config::default(), &entry, &test_analysis_seams())
        .expect("selective nested maps analyze");
    let consumer = package.nodes.values().find(|node| node.is_entry).unwrap();
    let instances: HashSet<_> = consumer
        .analysis
        .hir
        .items
        .iter()
        .filter_map(|item| {
            matches!(&item.kind, HirItemKind::Function(func) if func.field_walk_instance)
                .then_some(item.def_id)
        })
        .collect();
    struct Calls<'a> {
        instances: &'a HashSet<radix_module::hir::DefId>,
        calls: Vec<radix_module::hir::DefId>,
    }
    impl HirVisitor for Calls<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Call(callee, _, _, _) = &expr.kind
                && let HirExpressionKind::Path(def) = callee.kind
            {
                assert!(
                    self.instances.contains(&def),
                    "unspecialized checked step: {def:?}"
                );
                self.calls.push(def);
            }
            walk_expr(self, expr);
        }
    }
    struct FindSteps<'a> {
        instances: &'a HashSet<radix_module::hir::DefId>,
        calls: Vec<radix_module::hir::DefId>,
    }
    impl HirVisitor for FindSteps<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MapFields { steps, .. } = &expr.kind
                && steps.len() == 3
            {
                let mut calls = Calls {
                    instances: self.instances,
                    calls: Vec::new(),
                };
                for step in steps {
                    calls.visit_block(&step.body);
                }
                self.calls.extend(calls.calls);
                return;
            }
            walk_expr(self, expr);
        }
    }
    let mut found = FindSteps {
        instances: &instances,
        calls: Vec::new(),
    };
    for item in &consumer.analysis.hir.items {
        if let HirItemKind::Function(func) = &item.kind
            && func.field_walk_instance
        {
            found.visit_function(func);
        }
    }
    assert_eq!(found.calls.len(), 3);
    assert_ne!(found.calls[0], found.calls[1]);
    assert_eq!(found.calls[0], found.calls[2]);
}
