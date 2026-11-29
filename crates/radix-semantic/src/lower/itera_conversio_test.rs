//! Head-binder conversion tails (`itera … sit j ↦ f32`, part 1 of the
//! 2026-11-26 ruling): lowering on the single-binder paths, the shared SEM016
//! conversion check, and the named series-site refusals.

use crate::test_support::{
    AnalyzedFixture, analyze_ok_la, analyze_source_with_config, assert_rejects_with_issue_la,
};
use crate::{PassConfig, locale::LocalePack};
use radix_hir::{HirExpression, HirExpressionKind, HirStatementKind};
use radix_target::Target;

fn analyze_scan_en(source: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

#[test]
fn scan_head_tail_lowers_conversion_local_and_typechecks_the_body() {
    let unit = analyze_scan_en(
        "@ public\nkernel scan_floats(tensor<f32, [4]> xs) → tensor<f32, [4]> {\n    return scan via sum from xs at [i] thread lane let j ↦ f32 {\n        return j\n    }\n}",
    );
    assert!(unit.success(), "{:?}", unit.diagnostics);
    let hir = unit.hir.as_ref().expect("hir");
    let radix_hir::HirItemKind::Function(function) = &hir.items[0].kind else {
        panic!("expected function");
    };
    let body = function.body.as_ref().expect("function body");
    let HirStatementKind::Redde(Some(scan)) = &body.statements[0].kind else {
        panic!("expected scan return");
    };
    let HirExpressionKind::Scan { binding, body, .. } = &scan.kind else {
        panic!("expected Scan HIR");
    };
    let first = body.statements.first().expect("conversion local");
    let HirStatementKind::Local(local) = &first.kind else {
        panic!("expected leading Local, got {:?}", first.kind);
    };
    assert_eq!(unit.interner.resolve(local.name), "j");
    let init = local.init.as_ref().expect("conversion initializer");
    let HirExpressionKind::Conversio { source, .. } = &init.kind else {
        panic!("expected conversion, got {:?}", init.kind);
    };
    assert!(matches!(source.kind, HirExpressionKind::Path(source) if source == binding.0));
}

/// The first `Itera` expression statement in the entry block.
fn entry_itera(unit: &AnalyzedFixture) -> &HirExpression {
    let hir = unit.hir.as_ref().expect("hir");
    let entry = hir.entry.as_ref().expect("entry");
    entry
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Expr(expr) => match &expr.kind {
                HirExpressionKind::Itera { .. } => Some(expr),
                _ => None,
            },
            _ => None,
        })
        .expect("entry itera")
}

/// `for exclusive 16 let j ↦ f32` lowers to an `Itera` over a hidden
/// `__itera_element_0` binder whose body's first statement is a `Local j`
/// initialized with a `Conversio` reading the hidden binder's path.
#[test]
fn exclusive_range_head_tail_lowers_hidden_binder_and_leading_local() {
    let unit =
        analyze_ok_la("incipit {\n    itera ante 16 sit j ↦ f32 {\n        nota j\n    }\n}");
    let itera = entry_itera(&unit);
    let HirExpressionKind::Itera {
        binding,
        binding_name,
        body,
        ..
    } = &itera.kind
    else {
        panic!("expected itera");
    };
    assert_eq!(unit.interner.resolve(*binding_name), "__itera_element_0");
    let first = body.statements.first().expect("body statements");
    let HirStatementKind::Local(local) = &first.kind else {
        panic!("expected a leading Local, got {:?}", first.kind);
    };
    assert_eq!(unit.interner.resolve(local.name), "j");
    let Some(init) = &local.init else {
        panic!("local j needs an init");
    };
    let HirExpressionKind::Conversio { source, .. } = &init.kind else {
        panic!("expected a Conversio init, got {:?}", init.kind);
    };
    let HirExpressionKind::Path(source_def) = source.kind else {
        panic!("expected a Path source, got {:?}", source.kind);
    };
    assert_eq!(
        source_def, *binding,
        "conversion must read the hidden binder"
    );
}

/// The head conversion is the ordinary `↦`: float to integer still requires
/// rounding, exactly as the body form does.
#[test]
fn head_tail_float_to_integer_requires_rounding_like_the_body_form() {
    assert_rejects_with_issue_la(
        "functio proba(f32 v) → vacuum {\n    itera ex [v, v] sit y ↦ numerus {\n        tacet\n    }\n}",
        "float_to_integer_requires_rounding",
    );
}

/// Series loop shapes keep the pending refusal: a tail on a lockstep binder,
/// a range-product binder, or a nested multi-binder clause reports SEM008 and
/// is never silently dropped.
#[test]
fn series_sites_refuse_head_tails_by_name() {
    assert_rejects_with_issue_la(
        "incipit {\n    sit _ xs ← [1, 2]\n    sit _ ys ← [3, 4]\n    itera ex xs cum ys sit x ↦ f32 cum y {\n        tacet\n    }\n}",
        "itera_binder_conversio_series_pending",
    );
    assert_rejects_with_issue_la(
        "incipit {\n    itera ante 4 sit i ↦ f32 cum j {\n        tacet\n    }\n}",
        "itera_binder_conversio_series_pending",
    );
    assert_rejects_with_issue_la(
        "incipit {\n    sit _ xs ← [1, 2]\n    sit _ ys ← [3, 4]\n    sit _ vs ← [5, 6]\n    itera ex xs cum ys, ex vs sit a cum b ↦ f32, c {\n        tacet\n    }\n}",
        "itera_binder_conversio_series_pending",
    );
}

/// A `⊥` default resolves while only earlier binders are in scope, so it
/// cannot read the binder the tail itself declares.
#[test]
fn tail_default_cannot_name_its_own_binder() {
    assert_rejects_with_issue_la(
        "incipit {\n    sit _ xs ← [1, 2]\n    itera ex xs sit j ↦ numerus ⊥ j {\n        tacet\n    }\n}",
        "undefined_name",
    );
}

#[test]
fn lockstep_sources_resolve_before_shadowing_binders() {
    let unit = analyze_ok_la(
        "incipit {\n    sit _ xs ← [1, 2]\n    sit _ ys ← [3, 4]\n    itera ex xs cum ys sit xs cum ys { nota xs, ys }\n}",
    );
    let entry = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Local(xs) = &entry.statements[0].kind else {
        panic!("xs local")
    };
    let HirStatementKind::Local(ys) = &entry.statements[1].kind else {
        panic!("ys local")
    };
    let HirStatementKind::Expr(loop_expr) = &entry.statements[2].kind else {
        panic!("loop")
    };
    let HirExpressionKind::IteraLockstep {
        sources,
        bindings,
        body,
        ..
    } = &loop_expr.kind
    else {
        panic!("lockstep")
    };
    assert!(matches!(sources[0].kind, HirExpressionKind::Path(id) if id == xs.def_id));
    assert!(matches!(sources[1].kind, HirExpressionKind::Path(id) if id == ys.def_id));
    assert_ne!(bindings[0].0, xs.def_id);
    assert_ne!(bindings[1].0, ys.def_id);
    #[derive(Default)]
    struct Paths(Vec<radix_types::DefId>);
    impl radix_hir::visit::HirVisitor for Paths {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(id) = expr.kind {
                self.0.push(id);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut paths = Paths::default();
    radix_hir::visit::HirVisitor::visit_block(&mut paths, body);
    assert!(paths.0.contains(&bindings[0].0));
    assert!(paths.0.contains(&bindings[1].0));
}

#[test]
fn lockstep_coordinate_does_not_shadow_source() {
    let unit = analyze_ok_la(
        "incipit {\n    sit _ xs ← [1, 2]\n    sit _ i ← [3, 4]\n    itera ex xs cum i apud [i] sit a cum b { nota i, a, b }\n}",
    );
    let entry = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Local(i) = &entry.statements[1].kind else {
        panic!("i local")
    };
    let HirStatementKind::Expr(loop_expr) = &entry.statements[2].kind else {
        panic!("loop")
    };
    let HirExpressionKind::IteraLockstep {
        sources,
        coordinates,
        ..
    } = &loop_expr.kind
    else {
        panic!("lockstep")
    };
    assert!(matches!(sources[1].kind, HirExpressionKind::Path(id) if id == i.def_id));
    assert_ne!(coordinates[0].0, i.def_id);
}

#[test]
fn nested_lockstep_sources_see_outer_range_binder_before_shadowing() {
    let unit = analyze_ok_la(
        "incipit {\n    itera ante 2, ex [i, i] cum [i, i] sit i, i cum j { nota i, j }\n}",
    );
    let outer = entry_itera(&unit);
    let HirExpressionKind::Itera { binding, body, .. } = &outer.kind else {
        panic!("outer range")
    };
    let HirStatementKind::Expr(inner) = &body.statements[0].kind else {
        panic!("inner loop")
    };
    let HirExpressionKind::IteraLockstep {
        sources,
        bindings,
        body,
        ..
    } = &inner.kind
    else {
        panic!("inner lockstep")
    };
    #[derive(Default)]
    struct Paths(Vec<radix_types::DefId>);
    impl radix_hir::visit::HirVisitor for Paths {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(id) = expr.kind {
                self.0.push(id);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    for source in sources {
        let mut paths = Paths::default();
        radix_hir::visit::HirVisitor::visit_expr(&mut paths, source);
        assert_eq!(paths.0, vec![*binding, *binding]);
    }
    assert_ne!(bindings[0].0, *binding);
    let mut paths = Paths::default();
    radix_hir::visit::HirVisitor::visit_block(&mut paths, body);
    assert!(paths.0.contains(&bindings[0].0));
    assert!(paths.0.contains(&bindings[1].0));
}
