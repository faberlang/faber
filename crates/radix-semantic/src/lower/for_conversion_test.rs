//! Head-binder conversion tails (`itera … sit j ↦ f32`, part 1 of the
//! 2026-11-26 ruling): lowering on the single-binder paths, the shared SEM016
//! conversion check, and series lowering.

use crate::test_support::{
    AnalyzedFixture, analyze_ok_la, analyze_source_la, analyze_source_with_config,
    assert_rejects_with_id_la,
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
    let HirStatementKind::Return(Some(scan)) = &body.statements[0].kind else {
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
    let HirExpressionKind::Conversion { source, .. } = &init.kind else {
        panic!("expected conversion, got {:?}", init.kind);
    };
    assert!(matches!(source.kind, HirExpressionKind::Path(source) if source == binding.0));
}

#[test]
fn scan_integer_binder_conversion_is_used_by_body() {
    let unit = analyze_scan_en(
        "@ public\nkernel scan_ints(tensor<i32, [4]> xs) → tensor<f32, [4]> {\n    return scan via sum from xs at [i] thread lane let j ↦ f32 {\n        return j\n    }\n}",
    );
    assert!(unit.success(), "{:?}", unit.diagnostics);
    let hir = unit.hir.as_ref().expect("hir");
    let radix_hir::HirItemKind::Function(function) = &hir.items[0].kind else {
        panic!("expected function");
    };
    let HirStatementKind::Return(Some(scan)) = &function.body.as_ref().unwrap().statements[0].kind
    else {
        panic!("expected scan return");
    };
    let HirExpressionKind::Scan { binding, body, .. } = &scan.kind else {
        panic!("expected scan");
    };
    let HirStatementKind::Local(local) = &body.statements[0].kind else {
        panic!("expected conversion local");
    };
    let HirExpressionKind::Conversion { source, .. } = &local.init.as_ref().unwrap().kind else {
        panic!("expected conversion");
    };
    assert!(matches!(source.kind, HirExpressionKind::Path(id) if id == binding.0));
    let HirStatementKind::Return(Some(result)) = &body.statements[1].kind else {
        panic!("expected body return");
    };
    assert!(matches!(result.kind, HirExpressionKind::Path(id) if id == local.def_id));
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
                HirExpressionKind::For { .. } => Some(expr),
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
    let HirExpressionKind::For {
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
    let HirExpressionKind::Conversion { source, .. } = &init.kind else {
        panic!("expected a Conversio init, got {:?}", init.kind);
    };
    let HirExpressionKind::Path(source_def) = source.kind else {
        panic!("expected a Path source, got {:?}", source.kind);
    };
    assert_eq!(
        source_def, *binding,
        "conversion must read the hidden binder"
    );
    assert_witness(&unit, itera, *binding, first.id);
}

/// The head conversion is the ordinary `↦`: float to integer still requires
/// rounding, exactly as the body form does.
#[test]
fn head_tail_float_to_integer_requires_rounding_like_the_body_form() {
    let head = analyze_source_la(
        "functio proba(f32 v) → vacuum { itera ex [v, v] sit y ↦ signatus { tacet } }",
    );
    let body = analyze_source_la(
        "functio proba(f32 v) → vacuum {\n itera ex [v, v] sit x {\n sit _ y ← x ↦ signatus\n tacet\n }\n}",
    );
    assert!(!head.success(), "head analysis must reject");
    assert!(!body.success(), "body analysis must reject");
    let expected = radix_diagnostics::DiagnosticId::FloatToIntegerRequiresRounding;
    let head_diag = head
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(expected))
        .expect("head diagnostic");
    let body_diag = body
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(expected))
        .expect("body diagnostic");
    assert!(head_diag.is_error(), "head diagnostic must be an error");
    assert!(body_diag.is_error(), "body diagnostic must be an error");
    assert_eq!(crate::semantic_spec(head_diag.kind).code, "SEM016");
    assert_eq!(
        crate::semantic_spec(head_diag.kind).code,
        crate::semantic_spec(body_diag.kind).code
    );
    assert_eq!(head_diag.args, body_diag.args);
}

/// The boundary corpus program lowers head and body conversions to the same
/// conversion target over integer loop binders. Runtime rounding is checked by
/// the corpus case.
#[test]
fn boundary_head_conversion_lowers_like_the_ordinary_body_conversion() {
    // The exact source of the corpus case's two boundary loops. The body
    // form must keep the ordinary conversion at the use site: under balbus a
    // parenthesized `print (j ↦ f32)` parses as a user call and is refused
    // with WriteCallee, so the print argument stays the unparenthesized
    // conversion, as in `int-to-float-rounding.fab`.
    const SOURCE: &str = "main {\n    for range 16777216 … 16777220 let j ↦ f32 {\n        print j\n    }\n\n    for range 16777216 … 16777220 let j {\n        print j ↦ f32\n    }\n}";
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let unit = analyze_source_with_config(SOURCE, config);
    assert!(unit.is_ok(), "diagnostics: {:?}", unit.diagnostics);
    let entry = unit
        .hir
        .as_ref()
        .expect("hir")
        .entry
        .as_ref()
        .expect("entry");
    let loops: Vec<&HirExpression> = entry
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Expr(expr) => match &expr.kind {
                HirExpressionKind::For { .. } => Some(expr),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(loops.len(), 2, "both boundary loops lower");
    let [head, plain] = [loops[0], loops[1]];

    let HirExpressionKind::For {
        binding: head_raw,
        binding_name: head_raw_name,
        binding_ty: head_raw_ty,
        guard_prelude_len: head_prelude,
        body: head_body,
        ..
    } = &head.kind
    else {
        panic!("head form lowers through For");
    };
    let HirExpressionKind::For {
        binding: plain_raw,
        binding_name: plain_name,
        binding_ty: plain_raw_ty,
        guard_prelude_len: plain_prelude,
        body: plain_body,
        ..
    } = &plain.kind
    else {
        panic!("body form lowers through For");
    };
    assert_eq!(unit.interner.resolve(*head_raw_name), "__itera_element_0");
    assert_eq!(unit.interner.resolve(*plain_name), "j");

    // Stepping stays integer in the head form: the hidden binder carries
    // exactly the raw element type the plain form binds.
    assert_eq!(
        head_raw_ty, plain_raw_ty,
        "both loops iterate the same raw element type"
    );
    let raw_ty = head_raw_ty.expect("typed element binder");
    let raw = unit.result.types.get(raw_ty);
    assert!(
        matches!(
            raw,
            radix_types::Type::Primitive(radix_types::Primitive::Int)
                | radix_types::Type::SizedNumeric(radix_types::Primitive::Int, _)
        ),
        "the boundary binder stays integer-stepped, got {raw:?}"
    );

    // The head form's authored `j` receives the ordinary conversion of the
    // hidden binder as a leading head-binding local.
    let first = head_body.statements.first().expect("head body statements");
    let HirStatementKind::Local(local) = &first.kind else {
        panic!("expected a leading Local, got {:?}", first.kind);
    };
    assert_eq!(unit.interner.resolve(local.name), "j");
    let init = local.init.as_ref().expect("conversion init");
    let HirExpressionKind::Conversion {
        target: head_target,
        ..
    } = &init.kind
    else {
        panic!("expected a Conversio init, got {:?}", init.kind);
    };
    let radix_hir::HirConversionTarget::Type(head_target_ty) = head_target;
    assert!(*head_prelude >= 1, "the conversion local is a head binding");
    assert_witness(&unit, head, *head_raw, first.id);

    // The plain form keeps its conversion in the body, over its own raw
    // binder, with the same target: identical nodes round identically.
    assert_eq!(*plain_prelude, 0, "the plain body carries no head bindings");

    /// Collect every `Conversion` whose source is a `Path`, as
    /// `(source def, target type)`.
    #[derive(Default)]
    struct Conversions(Vec<(radix_types::DefId, radix_types::TypeId)>);
    impl radix_hir::visit::HirVisitor for Conversions {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Conversion { source, target, .. } = &expr.kind {
                if let (HirExpressionKind::Path(id), radix_hir::HirConversionTarget::Type(ty)) =
                    (&source.kind, target)
                {
                    self.0.push((*id, *ty));
                }
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut head_sites = Conversions::default();
    radix_hir::visit::HirVisitor::visit_block(&mut head_sites, head_body);
    assert_eq!(
        head_sites.0,
        vec![(*head_raw, *head_target_ty)],
        "the head form converts the hidden binder exactly once"
    );
    let mut plain_sites = Conversions::default();
    radix_hir::visit::HirVisitor::visit_block(&mut plain_sites, plain_body);
    assert_eq!(
        plain_sites.0,
        vec![(*plain_raw, *head_target_ty)],
        "the body form runs the same conversion over its raw binder"
    );
    let conv_ty = unit.result.types.get(*head_target_ty);
    assert!(
        matches!(
            conv_ty,
            radix_types::Type::Primitive(radix_types::Primitive::Float)
                | radix_types::Type::SizedNumeric(radix_types::Primitive::Float, _)
                | radix_types::Type::PolicyFloat(..)
        ),
        "the boundary conversion targets the authored f32, got {conv_ty:?}"
    );
}

fn assert_witness(
    unit: &AnalyzedFixture,
    expr: &HirExpression,
    binder: radix_hir::DefId,
    stmt: radix_hir::HirId,
) {
    assert!(
        unit.presentation
            .loops
            .converted_binders
            .iter()
            .any(|record| record.expr == expr.id
                && record.binder == binder
                && record.local_stmt == stmt),
        "missing witness for {:?}",
        expr.id
    );
}

fn assert_series_locals(unit: &AnalyzedFixture, expr: &HirExpression) {
    let (bindings, body) = match &expr.kind {
        HirExpressionKind::ForRange { bindings, body, .. }
        | HirExpressionKind::ForLockstep { bindings, body, .. } => (bindings, body),
        other => panic!("expected series, got {other:?}"),
    };
    assert_ne!(bindings[0].0, bindings[1].0);
    assert_ne!(bindings[0].1, bindings[1].1);
    for (i, name) in ["a", "b"].iter().enumerate() {
        let HirStatementKind::Local(local) = &body.statements[i].kind else {
            panic!("conversion local")
        };
        assert_eq!(unit.interner.resolve(local.name), *name);
        let HirExpressionKind::Conversion { source, .. } = &local.init.as_ref().unwrap().kind
        else {
            panic!("conversion")
        };
        assert!(matches!(source.kind, HirExpressionKind::Path(id) if id == bindings[i].0));
        assert_witness(unit, expr, bindings[i].0, body.statements[i].id);
    }
}

#[test]
fn lockstep_series_conversion_locals() {
    let unit = analyze_ok_la(
        "incipit { itera ex [1, 2] cum [3, 4] sit a ↦ f32 cum b ↦ f32 { nota a, b } }",
    );
    let expr = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Expr(expr) = &expr.statements[0].kind else {
        panic!("loop")
    };
    assert_series_locals(&unit, expr);
}

#[test]
fn joined_range_lockstep_conversion_locals() {
    // Joined ranges dispatch to lockstep, not the single-source range product.
    let unit =
        analyze_ok_la("incipit { itera ab 0‥2 cum 1‥3 sit a ↦ f32 cum b ↦ f32 { nota a, b } }");
    let expr = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Expr(expr) = &expr.statements[0].kind else {
        panic!("loop")
    };
    assert!(matches!(expr.kind, HirExpressionKind::ForLockstep { .. }));
    assert_series_locals(&unit, expr);
}

#[test]
fn range_product_conversion_locals() {
    let unit = analyze_source_la("incipit { itera ab 0‥2 sit a ↦ f32 cum b ↦ f32 { nota a, b } }");
    assert!(unit.diagnostics.iter().any(|d| d.diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::ForLoopRangeSourceBinderArityMismatch)));
    let expr = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Expr(expr) = &expr.statements[0].kind else {
        panic!("loop")
    };
    assert!(matches!(expr.kind, HirExpressionKind::ForRange { .. }));
    assert_series_locals(&unit, expr);
}

#[test]
fn nested_ordinary_tails_precede_their_own_clause_bodies() {
    let unit = analyze_ok_la("incipit { itera ante 2, ante 3 sit i ↦ f32, j ↦ f32 { nota i, j } }");
    let HirExpressionKind::For {
        binding: outer_binding,
        body,
        ..
    } = &entry_itera(&unit).kind
    else {
        panic!("outer loop")
    };
    let HirStatementKind::Local(outer_local) = &body.statements[0].kind else {
        panic!("outer conversion")
    };
    let HirExpressionKind::Conversion { source, .. } = &outer_local.init.as_ref().unwrap().kind
    else {
        panic!("outer initializer")
    };
    assert!(matches!(source.kind, HirExpressionKind::Path(id) if id == *outer_binding));
    let HirStatementKind::Expr(inner) = &body.statements[1].kind else {
        panic!("inner loop")
    };
    let HirExpressionKind::For {
        binding: inner_binding,
        body: inner_body,
        ..
    } = &inner.kind
    else {
        panic!("inner itera")
    };
    let HirStatementKind::Local(inner_local) = &inner_body.statements[0].kind else {
        panic!("inner conversion")
    };
    let HirExpressionKind::Conversion { source, .. } = &inner_local.init.as_ref().unwrap().kind
    else {
        panic!("inner initializer")
    };
    assert!(matches!(source.kind, HirExpressionKind::Path(id) if id == *inner_binding));
    assert_ne!(outer_binding, inner_binding);
    assert_witness(
        &unit,
        entry_itera(&unit),
        *outer_binding,
        body.statements[0].id,
    );
    assert_witness(&unit, inner, *inner_binding, inner_body.statements[0].id);
}

#[test]
fn nested_range_conversion_locals() {
    let unit = analyze_source_la(
        "incipit { itera ante 2, ab 0‥2 sit i, a ↦ f32 cum b ↦ f32 { nota i, a, b } }",
    );
    assert!(unit.diagnostics.iter().any(|d| d.diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::ForLoopRangeSourceBinderArityMismatch)));
    let HirExpressionKind::For { body, .. } = &entry_itera(&unit).kind else {
        panic!("outer loop")
    };
    let HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!("inner loop")
    };
    assert_series_locals(&unit, expr);
}

#[test]
fn nested_lockstep_conversion_locals() {
    let unit = analyze_ok_la(
        "incipit { itera ante 2, ex [1, 2] cum [3, 4] sit i, a ↦ f32 cum b ↦ f32 { nota i, a, b } }",
    );
    let HirExpressionKind::For { body, .. } = &entry_itera(&unit).kind else {
        panic!("outer loop")
    };
    let HirStatementKind::Expr(expr) = &body.statements[0].kind else {
        panic!("inner loop")
    };
    assert_series_locals(&unit, expr);
}

#[test]
fn series_tail_default_sees_earlier_binder_and_outer_hidden_name() {
    let unit = analyze_ok_la(
        "incipit { sit _ __itera_element_0 ← 7 itera ex [1, 2] cum [3, 4] sit a ↦ signatus ⊥ __itera_element_0 cum b ↦ signatus ⊥ a { nota a, b } }",
    );
    let entry = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Local(outer) = &entry.statements[0].kind else {
        panic!("outer local")
    };
    let HirStatementKind::Expr(expr) = &entry.statements[1].kind else {
        panic!("loop")
    };
    let HirExpressionKind::ForLockstep { body, .. } = &expr.kind else {
        panic!("series")
    };
    let HirStatementKind::Local(a) = &body.statements[0].kind else {
        panic!("a")
    };
    let HirStatementKind::Local(b) = &body.statements[1].kind else {
        panic!("b")
    };
    for (local, expected) in [(a, outer.def_id), (b, a.def_id)] {
        let HirExpressionKind::Conversion {
            recovery: Some(recovery),
            ..
        } = &local.init.as_ref().unwrap().kind
        else {
            panic!("fallback")
        };
        assert!(matches!(recovery.kind, HirExpressionKind::Path(id) if id == expected));
    }
}

/// A `⊥` default resolves while only earlier binders are in scope, so it
/// cannot read the binder the tail itself declares.
#[test]
fn tail_default_cannot_name_its_own_binder() {
    assert_rejects_with_id_la(
        "incipit {\n    sit _ xs ← [1, 2]\n    itera ex xs sit j ↦ signatus ⊥ j {\n        tacet\n    }\n}",
        radix_diagnostics::DiagnosticId::UndefinedName,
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
    let HirExpressionKind::ForLockstep {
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
    let HirExpressionKind::ForLockstep {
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
    let HirExpressionKind::For { binding, body, .. } = &outer.kind else {
        panic!("outer range")
    };
    let HirStatementKind::Expr(inner) = &body.statements[0].kind else {
        panic!("inner loop")
    };
    let HirExpressionKind::ForLockstep {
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

#[test]
fn series_tail_own_name_resolves_outer_and_avoids_group_collision() {
    let unit = analyze_source_la(
        "incipit { sit _ b ← 7 itera ex [1, 2] cum [3, 4] sit __itera_element_0 cum b ↦ signatus ⊥ b { nota __itera_element_0, b } }",
    );
    let entry = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Local(outer) = &entry.statements[0].kind else {
        panic!("outer")
    };
    let HirStatementKind::Expr(expr) = &entry.statements[1].kind else {
        panic!("loop")
    };
    let HirExpressionKind::ForLockstep { bindings, body, .. } = &expr.kind else {
        panic!("series")
    };
    assert_ne!(bindings[0].1, bindings[1].1);
    let HirStatementKind::Local(local) = &body.statements[0].kind else {
        panic!("local")
    };
    let HirExpressionKind::Conversion {
        recovery: Some(recovery),
        ..
    } = &local.init.as_ref().unwrap().kind
    else {
        panic!("fallback")
    };
    assert!(matches!(recovery.kind, HirExpressionKind::Path(id) if id == outer.def_id));
}

#[test]
fn ordinary_tail_does_not_capture_outer_synthetic_spelling() {
    let unit = analyze_ok_la(
        "incipit { sit _ __itera_element_0 ← 7 itera ante 2 sit a ↦ signatus ⊥ __itera_element_0 { nota a } }",
    );
    let entry = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Local(outer) = &entry.statements[0].kind else {
        panic!("outer")
    };
    let HirStatementKind::Expr(expr) = &entry.statements[1].kind else {
        panic!("loop")
    };
    let HirExpressionKind::For { body, .. } = &expr.kind else {
        panic!("itera")
    };
    let HirStatementKind::Local(local) = &body.statements[0].kind else {
        panic!("local")
    };
    let HirExpressionKind::Conversion {
        recovery: Some(recovery),
        ..
    } = &local.init.as_ref().unwrap().kind
    else {
        panic!("fallback")
    };
    assert!(matches!(recovery.kind, HirExpressionKind::Path(id) if id == outer.def_id));
}

#[test]
fn mutable_series_tail_keeps_mutability_and_earlier_plain_binder() {
    let unit = analyze_ok_la(
        "incipit { itera ex [1, 2] cum [3, 4] varia a cum b ↦ signatus ⊥ a { b ← 4 nota a, b } }",
    );
    let entry = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Expr(expr) = &entry.statements[0].kind else {
        panic!("loop")
    };
    let HirExpressionKind::ForLockstep { bindings, body, .. } = &expr.kind else {
        panic!("series")
    };
    let HirStatementKind::Local(local) = &body.statements[0].kind else {
        panic!("conversion local")
    };
    assert!(local.mutable);
    let HirExpressionKind::Conversion {
        recovery: Some(recovery),
        ..
    } = &local.init.as_ref().unwrap().kind
    else {
        panic!("fallback")
    };
    assert!(matches!(recovery.kind, HirExpressionKind::Path(id) if id == bindings[0].0));
}

#[test]
fn mutable_single_tail_preserves_outer_fallback_and_hidden_binder() {
    let unit = analyze_ok_la(
        "incipit { sit signatus fallback ← 2 itera ante 4 varia j ↦ signatus ⊥ fallback { j ← 3 nota j } }",
    );
    let entry = unit.hir.as_ref().unwrap().entry.as_ref().unwrap();
    let HirStatementKind::Local(outer) = &entry.statements[0].kind else {
        panic!("outer fallback")
    };
    let HirExpressionKind::For {
        binding,
        mutable,
        body,
        ..
    } = &entry_itera(&unit).kind
    else {
        panic!("loop")
    };
    assert!(*mutable);
    let HirStatementKind::Local(local) = &body.statements[0].kind else {
        panic!("conversion local")
    };
    assert!(local.mutable);
    let HirExpressionKind::Conversion {
        source,
        recovery: Some(recovery),
        ..
    } = &local.init.as_ref().unwrap().kind
    else {
        panic!("conversion with fallback")
    };
    assert!(matches!(source.kind, HirExpressionKind::Path(id) if id == *binding));
    assert!(matches!(recovery.kind, HirExpressionKind::Path(id) if id == outer.def_id));
}

#[test]
fn thread_lane_directive_preserves_outer_binding() {
    use radix_hir::visit::{HirVisitor, walk_expr};

    #[derive(Default)]
    struct Paths(Vec<radix_types::DefId>);
    impl HirVisitor for Paths {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(id) = expr.kind {
                self.0.push(id);
            }
            walk_expr(self, expr);
        }
    }

    for statement in [
        "for from xs at [i] thread lane let v { let i32 result ← lane }",
        "for from xs, from xs at [i, j] thread lane let v, w { let i32 result ← lane }",
        "let i32 result ← reduce via sum from xs at [i] thread lane let v { return lane }",
        "let tensor<i32, [4]> result ← scan via sum from xs at [i] thread lane let v { return lane }",
    ] {
        let source = format!(
            "@ public\nkernel test(tensor<i32, [4]> xs) → void {{ let i32 lane ← 100 {statement} }}"
        );
        let unit = analyze_scan_en(&source);
        assert!(unit.success(), "{statement}: {:?}", unit.diagnostics);
        let hir = unit.hir.as_ref().expect("hir");
        let radix_hir::HirItemKind::Function(function) = &hir.items[0].kind else {
            panic!("function")
        };
        let body = function.body.as_ref().expect("body");
        let HirStatementKind::Local(outer) = &body.statements[0].kind else {
            panic!("outer")
        };
        let mut paths = Paths::default();
        paths.visit_block(body);
        assert!(
            paths.0.contains(&outer.def_id),
            "outer lane not resolved: {statement}; {:?}",
            unit.diagnostics
        );
        let unbound =
            format!("@ public\nkernel test(tensor<i32, [4]> xs) → void {{ {statement} }}");
        let unit = analyze_scan_en(&unbound);
        assert!(
            unit.diagnostics.iter().any(
                |d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownIdentifier)
            ),
            "directive must not bind lane: {statement}; {:?}",
            unit.diagnostics
        );
    }
}

/// `reducta … cum b sit j ↦ numerus cum k ↦ numerus ⊥ 7` lowers each converted
/// lockstep binder into the shared prelude, in binder order, once per element:
/// the raw member stays hidden and the authored name holds the converted value.
#[test]
fn reducta_lockstep_tails_lower_into_the_prelude_in_binder_order() {
    let unit = analyze_ok_la(
        "functio summa(tensor<i8, [4]> a, tensor<i8, [4]> b) → signatus {\n    redde reducta via summa ex a cum b sit j ↦ signatus cum k ↦ signatus ⊥ 7 si k ≻ 2 ∴ j + k\n}",
    );
    let hir = unit.hir.as_ref().expect("hir");
    let radix_hir::HirItemKind::Function(function) = &hir.items[0].kind else {
        panic!("expected function");
    };
    let body = function.body.as_ref().expect("function body");
    let HirStatementKind::Return(Some(value)) = &body.statements[0].kind else {
        panic!(
            "expected reduction return, got {:?}",
            body.statements[0].kind
        );
    };
    // A `return` store node wraps the term when it lands in the function's result slot.
    let reduction = match &value.kind {
        HirExpressionKind::Conversion { source, .. } => source.as_ref(),
        _ => value,
    };
    let HirExpressionKind::Reduction {
        lockstep,
        binding,
        prelude,
        raw_binding,
        filter,
        ..
    } = &reduction.kind
    else {
        panic!("expected Reduction HIR, got {:?}", reduction.kind);
    };
    let binding = binding.expect("authored primary binder");
    let extra = lockstep.first().expect("one lockstep binder");
    assert_eq!(unit.interner.resolve(binding.1), "j");
    assert_eq!(unit.interner.resolve(extra.binding.1), "k");
    assert_eq!(prelude.len(), 2, "one prelude local per converted binder");
    let defs: Vec<_> = prelude
        .iter()
        .map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => (local.def_id, local.name, local.init.as_ref()),
            _ => panic!("a prelude statement is an initialized local"),
        })
        .collect();
    assert_eq!(defs[0].0, binding.0, "the primary local defines j");
    assert_eq!(defs[1].0, extra.binding.0, "the second local defines k");
    let raw_primary = raw_binding.expect("primary raw binder").0;
    assert_ne!(raw_primary, binding.0);
    let raws: Vec<_> = defs
        .iter()
        .map(|(def, _, init)| {
            let Some(init) = init else {
                panic!("conversion local needs an init")
            };
            let HirExpressionKind::Conversion { source, .. } = &init.kind else {
                panic!("expected a Conversio init, got {:?}", init.kind);
            };
            let HirExpressionKind::Path(raw) = source.kind else {
                panic!("expected a Path source, got {:?}", source.kind);
            };
            (*def, raw)
        })
        .collect();
    assert_eq!(
        raws[0].1, raw_primary,
        "the primary converts its raw member"
    );
    let raw_extra = extra.raw_binding.expect("lockstep raw binder").0;
    assert_eq!(
        raws[1].1, raw_extra,
        "the lockstep binder converts its own raw member"
    );
    assert_ne!(raws[1].1, raw_primary, "each binder has its own hidden raw");
    assert_ne!(raws[1].1, extra.binding.0);
    assert_ne!(raws[1].1, binding.0);
    assert!(
        filter.is_some(),
        "the filter reads the converted lockstep binder"
    );
}

/// A prelude may hold only lockstep binders: the unconverted primary keeps the raw
/// element type while each converted member converts in its own ordered local.
#[test]
fn reducta_extras_only_prelude_keeps_the_primary_at_the_raw_element() {
    let unit = analyze_ok_la(
        "functio summa(tensor<i8, [4]> a, tensor<i8, [4]> b) → signatus {\n    redde reducta via summa ex a cum b sit j cum k ↦ signatus ⊥ 7 si k ≻ 2 ∴ (j ↦ signatus) + k\n}",
    );
    let hir = unit.hir.as_ref().expect("hir");
    let radix_hir::HirItemKind::Function(function) = &hir.items[0].kind else {
        panic!("expected function");
    };
    let body = function.body.as_ref().expect("function body");
    let HirStatementKind::Return(Some(value)) = &body.statements[0].kind else {
        panic!("expected reduction return");
    };
    let reduction = match &value.kind {
        HirExpressionKind::Conversion { source, .. } => source.as_ref(),
        _ => value,
    };
    let HirExpressionKind::Reduction {
        binding,
        lockstep,
        prelude,
        raw_binding,
        ..
    } = &reduction.kind
    else {
        panic!("expected Reduction HIR, got {:?}", reduction.kind);
    };
    let binding = binding.expect("authored primary binder");
    let extra = lockstep.first().expect("one lockstep binder");
    assert!(raw_binding.is_none(), "the primary binder is not converted");
    let raw_extra = extra.raw_binding.expect("lockstep raw binder").0;
    assert_ne!(raw_extra, extra.binding.0);
    assert_ne!(raw_extra, binding.0);
    assert_eq!(prelude.len(), 1, "only the converted member has a local");
    let HirStatementKind::Local(local) = &prelude[0].kind else {
        panic!("prelude statement is an initialized local");
    };
    assert_eq!(local.def_id, extra.binding.0);
    assert_ne!(binding.0, extra.binding.0);
    let Some(init) = &local.init else {
        panic!("conversion local needs an init");
    };
    let HirExpressionKind::Conversion { source, .. } = &init.kind else {
        panic!("expected Conversion init, got {:?}", init.kind);
    };
    assert!(
        matches!(source.kind, HirExpressionKind::Path(id) if id == raw_extra),
        "lockstep prelude local must convert its own raw binder"
    );
}
