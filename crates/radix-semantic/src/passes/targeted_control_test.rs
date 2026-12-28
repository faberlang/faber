//! Tests for targeted `break at [...]` / `continue at [...]` resolution and
//! destination-aware semantic flow passes (Epic #19 / Issue #174).

use crate::passes::{
    borrow, borrow_region, borrow_region_cfg, collect, definite_assignment, exhaustive,
    kernel_legality, normal_exit, resolve, return_path, thread_independence, typecheck,
};
use crate::{PassConfig, Resolver, SemanticError, ShapeObligationTable, TypeTable};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitorMut, walk_expr_mut, walk_stmt_mut};
use radix_hir::{
    ControlTargetId, DefId, HirControlTarget, HirExpression, HirExpressionKind, HirId, HirModule,
    HirStatement, HirStatementKind, TensorEdgePolicyTable,
};
use radix_lexer::{Interner, Symbol};
use radix_target::Target;

struct Run {
    hir: HirModule,
    types: TypeTable,
    diagnostics: Vec<SemanticError>,
    implicit_throw_sites: FxHashSet<HirId>,
}

impl Run {
    fn error_ids(&self) -> Vec<Option<DiagnosticId>> {
        self.diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.diagnostic_id)
            .collect()
    }

    fn has_error(&self, id: DiagnosticId) -> bool {
        self.diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(id))
    }
}

/// Collect `DefId`s by source name across the HIR, preferring `apud` loop
/// coordinates over outer items or locals that happen to share a spelling.
fn find_defs(hir: &HirModule, interner: &Interner) -> FxHashMap<String, DefId> {
    struct DefCollector<'a> {
        interner: &'a Interner,
        coords: FxHashMap<String, DefId>,
        others: FxHashMap<String, DefId>,
    }
    impl radix_hir::visit::HirVisitor for DefCollector<'_> {
        fn visit_def(&mut self, def_id: DefId, name: Symbol) {
            self.others
                .entry(self.interner.resolve(name).to_owned())
                .or_insert(def_id);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::For { coordinates, .. }
                | HirExpressionKind::ForLockstep { coordinates, .. } => {
                    for (def, name) in coordinates {
                        self.coords
                            .entry(self.interner.resolve(*name).to_owned())
                            .or_insert(*def);
                    }
                }
                _ => {}
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut collector = DefCollector {
        interner,
        coords: FxHashMap::default(),
        others: FxHashMap::default(),
    };
    radix_hir::visit::HirVisitor::visit_program(&mut collector, hir);
    let mut out = collector.others;
    out.extend(collector.coords);
    out
}

fn find_target(hir: &HirModule, interner: &Interner, names: &[&str]) -> HirControlTarget {
    let defs = find_defs(hir, interner);
    let coordinates = names
        .iter()
        .map(|name| {
            let def = *defs
                .get(*name)
                .unwrap_or_else(|| panic!("coordinate `{name}` not found in {defs:?}"));
            let sym = interner.lookup(name).unwrap();
            (def, sym)
        })
        .collect();
    HirControlTarget {
        coordinates,
        target_id: None,
    }
}

/// Patch the `index`-th bare `Break(None)` / `Continue(None)` in visitor order
/// into a targeted jump carrying `names`.
fn patch_jump_at(
    hir: &mut HirModule,
    interner: &Interner,
    is_break: bool,
    index: usize,
    names: &[&str],
) {
    let target = find_target(hir, interner, names);
    struct Patcher {
        is_break: bool,
        want: usize,
        seen: usize,
        target: HirControlTarget,
        patched: bool,
    }
    impl HirVisitorMut for Patcher {
        fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
            if !self.patched {
                let matches = if self.is_break {
                    matches!(stmt.kind, HirStatementKind::Break(None))
                } else {
                    matches!(stmt.kind, HirStatementKind::Continue(None))
                };
                if matches {
                    if self.seen == self.want {
                        stmt.kind = if self.is_break {
                            HirStatementKind::Break(Some(self.target.clone()))
                        } else {
                            HirStatementKind::Continue(Some(self.target.clone()))
                        };
                        self.patched = true;
                        return;
                    }
                    self.seen += 1;
                }
            }
            walk_stmt_mut(self, stmt);
        }
    }
    let mut patcher = Patcher {
        is_break,
        want: index,
        seen: 0,
        target,
        patched: false,
    };
    patcher.visit_program_mut(hir);
    assert!(
        patcher.patched,
        "did not find bare {} #{index}",
        if is_break { "break" } else { "continue" }
    );
}

fn patch_all_jumps(hir: &mut HirModule, interner: &Interner, is_break: bool, names: &[&str]) {
    let target = find_target(hir, interner, names);
    struct Patcher {
        is_break: bool,
        target: HirControlTarget,
    }
    impl HirVisitorMut for Patcher {
        fn visit_stmt_mut(&mut self, stmt: &mut HirStatement) {
            if self.is_break && matches!(stmt.kind, HirStatementKind::Break(None)) {
                stmt.kind = HirStatementKind::Break(Some(self.target.clone()));
                return;
            }
            if !self.is_break && matches!(stmt.kind, HirStatementKind::Continue(None)) {
                stmt.kind = HirStatementKind::Continue(Some(self.target.clone()));
                return;
            }
            walk_stmt_mut(self, stmt);
        }
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            walk_expr_mut(self, expr);
        }
    }
    let mut patcher = Patcher { is_break, target };
    patcher.visit_program_mut(hir);
}

fn run_en(source: &str, patch: impl FnOnce(&mut HirModule, &Interner)) -> Run {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    run_with_config(source, config, patch)
}

fn run_la(source: &str, patch: impl FnOnce(&mut HirModule, &Interner)) -> Run {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("la"))
            .unwrap(),
    );
    run_with_config(source, config, patch)
}

fn run_with_config(
    source: &str,
    config: PassConfig,
    patch: impl FnOnce(&mut HirModule, &Interner),
) -> Run {
    let pack = config.locale_pack.as_ref().unwrap();
    let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(
        source,
        pack as &dyn radix_lexer::KeywordPack,
    ));
    assert!(
        parsed.errors.is_empty(),
        "parse errors for {source}: {:?}",
        parsed.errors
    );
    let mut interner = parsed.interner;
    let program = parsed.program.expect("program");
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    let mut diagnostics = Vec::new();
    if let Err(errs) = collect::collect(&program, &mut resolver, &mut types) {
        diagnostics.extend(errs);
    }
    if let Err(errs) = resolve::resolve(&program, &mut resolver, &mut interner, &mut types) {
        diagnostics.extend(errs);
    }
    resolver.finish_deferred_rationals(&mut types);
    let (mut lowered, lower_errors) = crate::lower::lower_with_route_aliases(
        crate::lower::LowerRequest {
            program: &program,
            resolver: &mut resolver,
            types: &mut types,
            interner: &mut interner,
            cli_program: None,
            locale_pack: config.locale_pack.as_ref(),
            annotation_contracts: None,
        },
        &config.route_aliases,
    );
    assert!(
        lower_errors.is_empty(),
        "lower errors for {source}: {lower_errors:?}"
    );
    let mut hir = lowered.hir;
    patch(&mut hir, &interner);

    let mut shape_obligations = ShapeObligationTable::default();
    let mut tensor_edge_policies = TensorEdgePolicyTable::default();
    let mut dead_call_defaults = Vec::new();
    let mut callable_coercions = Vec::new();
    let mut implicit_throw_sites = FxHashSet::default();
    if let Err(errs) = typecheck::typecheck_with_config(
        &mut hir,
        &resolver,
        &mut types,
        Some(&mut interner),
        &config,
        None,
        Some(&mut lowered.presentation),
        Some(&lowered.comma_head_coords),
        Some(&lowered.member_name_spans),
        None,
        &mut shape_obligations,
        &mut tensor_edge_policies,
        &mut dead_call_defaults,
        &mut callable_coercions,
        &mut implicit_throw_sites,
    ) {
        diagnostics.extend(errs);
    }
    let enum_variants = exhaustive::collect_all_enum_variants(&hir, &resolver);
    let legality = kernel_legality::check_for_target(
        &hir,
        &resolver,
        &types,
        &interner,
        &tensor_edge_policies,
        config.target,
    );
    diagnostics.extend(legality.errors);
    diagnostics.extend(thread_independence::check(
        &hir,
        &types,
        &interner,
        config.target,
    ));
    let access_facts = crate::analyze_access_facts_with_types(&hir, &types);
    let region_facts =
        borrow_region::analyze_with_interner(&hir, &types, &access_facts, &interner).ok();
    if let Err(errs) =
        borrow::analyze_with_regions(&hir, &resolver, &types, &interner, region_facts.as_ref())
    {
        diagnostics.extend(errs);
    }
    if let Err(errs) = definite_assignment::analyze_with_throw_sites(
        &hir,
        &resolver,
        &types,
        &interner,
        &implicit_throw_sites,
    ) {
        diagnostics.extend(errs);
    }
    if let Err(errs) = return_path::analyze_with_throw_sites(
        &hir,
        &types,
        &enum_variants,
        Some(&implicit_throw_sites),
    ) {
        diagnostics.extend(errs);
    }
    Run {
        hir,
        types,
        diagnostics,
        implicit_throw_sites,
    }
}

fn first_targeted_jump(hir: &HirModule) -> Option<(bool, HirControlTarget)> {
    struct Finder(Option<(bool, HirControlTarget)>);
    impl radix_hir::visit::HirVisitor for Finder {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            if self.0.is_some() {
                return;
            }
            match &stmt.kind {
                HirStatementKind::Break(Some(t)) => self.0 = Some((true, t.clone())),
                HirStatementKind::Continue(Some(t)) => self.0 = Some((false, t.clone())),
                _ => radix_hir::visit::walk_stmt(self, stmt),
            }
        }
    }
    let mut finder = Finder(None);
    radix_hir::visit::HirVisitor::visit_program(&mut finder, hir);
    finder.0
}

fn collect_loop_ids(hir: &HirModule) -> Vec<HirId> {
    struct Finder(Vec<HirId>);
    impl radix_hir::visit::HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if matches!(
                expr.kind,
                HirExpressionKind::For { .. }
                    | HirExpressionKind::ForLockstep { .. }
                    | HirExpressionKind::ForRange { .. }
                    | HirExpressionKind::ForFields { .. }
            ) {
                self.0.push(expr.id);
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = Finder(Vec::new());
    radix_hir::visit::HirVisitor::visit_program(&mut finder, hir);
    finder.0
}

fn first_fn_body(hir: &HirModule) -> &radix_hir::HirBlock {
    hir.items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) => f.body.as_ref(),
            _ => None,
        })
        .expect("function body")
}

// ---------------------------------------------------------------------------
// 1. Resolution across nested loops, tensors, comma heads, maps, range, fields
// ---------------------------------------------------------------------------

#[test]
fn sequential_nested_break_and_continue_resolve_to_exact_owners() {
    let source = r"
fn f(list<signed> xs, list<signed> ys) → void {
    for from xs at [i] let x {
        for from ys at [j] let y {
            if x ≡ y { break }
            if x ≺ y { continue }
        }
    }
}
";
    let run = run_en(source, |hir, interner| {
        patch_jump_at(hir, interner, true, 0, &["i"]);
        patch_jump_at(hir, interner, false, 0, &["i"]);
    });
    assert!(run.error_ids().is_empty(), "{:?}", run.diagnostics);
    let loops = collect_loop_ids(&run.hir);
    assert_eq!(loops.len(), 2);
    let (is_break, target) = first_targeted_jump(&run.hir).unwrap();
    assert!(is_break);
    assert_eq!(
        target.target_id,
        Some(ControlTargetId::Sequential(loops[0], 0))
    );
}

#[test]
fn shaped_matrix_axes_target_distinct_levels() {
    let source = r"
fn f(matrix<f32, [2, 3]> m) → void {
    for from m at [r, c] let v {
        if v ≡ 0.0 { break }
        if v ≺ 0.0 { continue }
    }
}
";
    let run = run_en(source, |hir, interner| {
        patch_jump_at(hir, interner, true, 0, &["r"]);
        patch_jump_at(hir, interner, false, 0, &["c"]);
    });
    assert!(run.error_ids().is_empty(), "{:?}", run.diagnostics);
    let loops = collect_loop_ids(&run.hir);
    assert_eq!(loops.len(), 1);
    let mut found = Vec::new();
    struct Jumps<'a>(&'a mut Vec<Option<ControlTargetId>>);
    impl radix_hir::visit::HirVisitor for Jumps<'_> {
        fn visit_stmt(&mut self, stmt: &HirStatement) {
            match &stmt.kind {
                HirStatementKind::Break(Some(t)) | HirStatementKind::Continue(Some(t)) => {
                    self.0.push(t.target_id);
                }
                _ => radix_hir::visit::walk_stmt(self, stmt),
            }
        }
    }
    radix_hir::visit::HirVisitor::visit_program(&mut Jumps(&mut found), &run.hir);
    assert_eq!(
        found,
        vec![
            Some(ControlTargetId::Sequential(loops[0], 0)),
            Some(ControlTargetId::Sequential(loops[0], 1)),
        ]
    );
}

#[test]
fn composite_map_whole_tuple_accepted_partial_and_misordered_rejected() {
    let source = r"
functio f(tabula<iuncta<textus, signatus>, signatus> m) → vacuum {
    itera ex m apud [region, year] sit v {
        si v ≻ 0 { rumpe }
    }
}
";
    let ok = run_la(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["region", "year"]);
    });
    assert!(ok.error_ids().is_empty(), "{:?}", ok.diagnostics);

    let partial = run_la(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["region"]);
    });
    assert!(
        partial.has_error(DiagnosticId::TargetedControlGroupMismatch),
        "{:?}",
        partial.diagnostics
    );

    let reversed = run_la(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["year", "region"]);
    });
    assert!(
        reversed.has_error(DiagnosticId::TargetedControlGroupMismatch),
        "{:?}",
        reversed.diagnostics
    );
}

#[test]
fn duplicate_and_mixed_coordinates_report_e2034() {
    let source = r"
fn f(list<signed> xs, list<signed> ys) → void {
    for from xs at [i] let x {
        for from ys at [j] let y {
            if x ≡ y { break }
        }
    }
}
";
    let dup = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["i", "i"]);
    });
    assert!(
        dup.has_error(DiagnosticId::TargetedControlGroupMismatch),
        "{:?}",
        dup.diagnostics
    );

    let mixed = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["i", "j"]);
    });
    assert!(
        mixed.has_error(DiagnosticId::TargetedControlGroupMismatch),
        "{:?}",
        mixed.diagnostics
    );
}

#[test]
fn unknown_or_ordinary_local_coordinate_reports_e2033() {
    let source = r"
fn f(list<signed> xs) → void {
    let signed other ← 0
    for from xs at [i] let x {
        if x ≡ other { break }
    }
}
";
    let run = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["other"]);
    });
    assert!(
        run.has_error(DiagnosticId::TargetedControlUnknownCoordinate),
        "{:?}",
        run.diagnostics
    );
}

#[test]
fn range_materialized_coordinate_remains_targetable() {
    let source = r"
fn f(signed h) → void {
    for exclusive h at [i] let x {
        if x ≡ 2 { continue }
    }
}
";
    let run = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, false, &["i"]);
    });
    assert!(run.error_ids().is_empty(), "{:?}", run.diagnostics);
    let loops = collect_loop_ids(&run.hir);
    let (_, target) = first_targeted_jump(&run.hir).unwrap();
    assert_eq!(
        target.target_id,
        Some(ControlTargetId::Sequential(loops[0], 0))
    );
}

#[test]
fn record_field_walk_resolves_targeted_break_across_unrolled_steps() {
    let source = r#"
functio f(ratio<a: signatus, b: signatus> r) → vacuum {
    itera ex r apud [k] sit v {
        si k ≡ "a" { rumpe }
    }
}
"#;
    let run = run_la(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["k"]);
    });
    assert!(run.error_ids().is_empty(), "{:?}", run.diagnostics);
}

#[test]
fn comma_head_sequential_coordinates_resolve_separately_and_reject_mixing() {
    let source = r"
functio f() → vacuum {
    itera ab 0‥2, ab 0‥3 apud [i, j] sit a, b {
        si a ≡ b { rumpe }
    }
}
";
    let ok = run_la(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["i"]);
    });
    assert!(ok.error_ids().is_empty(), "{:?}", ok.diagnostics);

    let mixed = run_la(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["i", "j"]);
    });
    assert!(
        mixed.has_error(DiagnosticId::TargetedControlGroupMismatch),
        "{:?}",
        mixed.diagnostics
    );
}

// ---------------------------------------------------------------------------
// 2. Exit algebra & return_path
// ---------------------------------------------------------------------------

#[test]
fn normal_exit_and_return_path_route_targeted_breaks_to_exact_owner() {
    // Nested finite-outer / unbounded-inner with a synthetic outer-targeted break
    // proves the inner unbounded loop does NOT finish normally while the outer does.
    let nested_unbounded = r"
functio g(lista<signatus> xs, lista<signatus> ys) → signatus {
    itera ex xs apud [outer] sit a {
        itera ex ys apud [inner] sit b {
            rumpe
        }
    }
}
";
    // Convert both loop iterators to unbounded `0…∞` in the HIR after lowering
    // (or directly test `ExitAnalysis` + `return_path` on unbounded `For`).
    let make_unbounded = |hir: &mut HirModule| {
        struct Unbound;
        impl HirVisitorMut for Unbound {
            fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
                if let HirExpressionKind::For { iter, .. } = &mut expr.kind {
                    *iter = Box::new(HirExpression {
                        id: iter.id,
                        kind: HirExpressionKind::Range {
                            start: Box::new(HirExpression {
                                id: HirId(900_001),
                                kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
                                ty: None,
                                span: iter.span,
                            }),
                            end: Box::new(HirExpression {
                                id: HirId(900_002),
                                kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Infinity),
                                ty: None,
                                span: iter.span,
                            }),
                            step: None,
                            implied_start: false,
                            kind: radix_hir::HirRangeKind::Inclusive,
                            descending: false,
                            step_fact: radix_hir::HirRangeStepFact::Absent,
                        },
                        ty: iter.ty,
                        span: iter.span,
                    });
                }
                walk_expr_mut(self, expr);
            }
        }
        Unbound.visit_program_mut(hir);
    };

    let to_outer = run_la(nested_unbounded, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["outer"]);
        make_unbounded(hir);
    });
    let loops = collect_loop_ids(&to_outer.hir);
    assert_eq!(loops.len(), 2);
    let analysis = normal_exit::ExitAnalysis::new(&to_outer.types)
        .with_throw_sites(&to_outer.implicit_throw_sites);
    let func = first_fn_body(&to_outer.hir);
    let outer_expr = match &func.statements[0].kind {
        HirStatementKind::Expr(e) => e,
        _ => panic!("expected outer loop"),
    };
    let inner_expr = match &outer_expr.kind {
        HirExpressionKind::For { body, .. } => match &body.statements[0].kind {
            HirStatementKind::Expr(e) => e,
            _ => panic!("expected inner loop"),
        },
        _ => panic!("expected For"),
    };
    let inner_exits = analysis.expr(inner_expr);
    assert!(
        !inner_exits.has(normal_exit::Exits::NORMAL),
        "infinite inner loop breaking to outer must not complete normally"
    );
    assert!(inner_exits.has_targeted_break_for(loops[0]));
    assert!(!inner_exits.has_targeted_continue_for(loops[0]));
    assert!(
        analysis.expr(outer_expr).has(normal_exit::Exits::NORMAL),
        "outer loop must complete normally when targeted by inner break"
    );
    assert!(
        to_outer.has_error(DiagnosticId::ControlFlowFallthrough),
        "return_path must diagnose fallthrough when outer loop exits normally: {:?}",
        to_outer.diagnostics
    );

    let to_inner = run_la(nested_unbounded, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["inner"]);
        make_unbounded(hir);
    });
    assert!(
        !to_inner.has_error(DiagnosticId::ControlFlowFallthrough),
        "return_path must NOT diagnose fallthrough when only inner loop breaks: {:?}",
        to_inner.diagnostics
    );
}

#[test]
fn breakable_do_block_does_not_swallow_targeted_outer_break() {
    let source = r"
functio f(lista<signatus> xs) → signatus {
    itera ex xs apud [outer] sit a {
        fac {
            rumpe
        }
    }
}
";
    let run = run_la(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["outer"]);
        if let Some(body) = hir.items.iter_mut().find_map(|item| match &mut item.kind {
            radix_hir::HirItemKind::Function(f) => f.body.as_mut(),
            _ => None,
        }) && let HirStatementKind::Expr(outer_expr) = &mut body.statements[0].kind
            && let HirExpressionKind::For { iter, .. } = &mut outer_expr.kind
        {
            *iter = Box::new(HirExpression {
                id: iter.id,
                kind: HirExpressionKind::Range {
                    start: Box::new(HirExpression {
                        id: HirId(900_003),
                        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
                        ty: None,
                        span: iter.span,
                    }),
                    end: Box::new(HirExpression {
                        id: HirId(900_004),
                        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Infinity),
                        ty: None,
                        span: iter.span,
                    }),
                    step: None,
                    implied_start: false,
                    kind: radix_hir::HirRangeKind::Inclusive,
                    descending: false,
                    step_fact: radix_hir::HirRangeStepFact::Absent,
                },
                ty: iter.ty,
                span: iter.span,
            });
        }
    });
    assert!(
        run.has_error(DiagnosticId::ControlFlowFallthrough),
        "breakable `do` must let targeted outer break pass through: {:?}",
        run.diagnostics
    );
    let func = first_fn_body(&run.hir);
    let outer_expr = match &func.statements[0].kind {
        HirStatementKind::Expr(e) => e,
        _ => panic!("expected outer loop"),
    };
    let do_expr = match &outer_expr.kind {
        HirExpressionKind::For { body, .. } => match &body.statements[0].kind {
            HirStatementKind::Expr(e) => e,
            _ => panic!("expected do block"),
        },
        _ => panic!("expected For"),
    };
    let analysis = normal_exit::ExitAnalysis::new(&run.types);
    assert!(
        !analysis.expr(do_expr).has(normal_exit::Exits::NORMAL),
        "breakable block must not turn targeted outer break into normal exit"
    );
}

// ---------------------------------------------------------------------------
// 3. Definite assignment & promise flow
// ---------------------------------------------------------------------------

#[test]
fn definite_assignment_respects_targeted_break_in_branch() {
    let source = r"
functio f(lista<signatus> xs, lista<signatus> ys) → signatus {
    itera ex xs apud [i] sit x {
        varia signatus out
        itera ex ys apud [j] sit y {
            si x ≡ y {
                rumpe
            } secus {
                out ← y
            }
            sit signatus tmp ← out
        }
    }
    redde 0
}
";
    let run = run_la(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["i"]);
    });
    assert!(
        !run.has_error(DiagnosticId::PossiblyUninitialized),
        "branch ending in targeted break must not poison join: {:?}",
        run.diagnostics
    );
}

#[test]
fn promise_dropped_across_targeted_continue_to_outer_loop() {
    let source = r#"
functio fetch() fiet → signatus ⇥ textus { iace "bad" }
functio consume(fiet<signatus ⇥ textus> p) → bivalens { redde consume(p) }
functio test(lista<signatus> xs, lista<signatus> ys) {
    varia fiet<signatus ⇥ textus> pending ← fetch()
    consume(pending)

    itera ex xs apud [outer] sit x {
        itera ex ys apud [inner] sit y {
            si consume(pending ← fetch()) {
                perge
            }
        }
        consume(pending)
    }
}
"#;
    let to_outer = run_la(source, |hir, interner| {
        patch_all_jumps(hir, interner, false, &["outer"]);
    });
    assert!(
        to_outer.has_error(DiagnosticId::FailablePromiseDropped),
        "pending promise reaching outer header via targeted continue must be diagnosed: {:?}",
        to_outer.diagnostics
    );
}

// ---------------------------------------------------------------------------
// 4. borrow_region_cfg & borrow_own_arg
// ---------------------------------------------------------------------------

#[test]
fn borrow_region_cfg_routes_targeted_break_and_continue_to_outer_loop() {
    let source = r"
fn f(list<signed> xs, list<signed> ys) → void {
    for from xs at [i] let x {
        for from ys at [j] let y {
            if x ≡ y { break }
            if x ≺ y { continue }
        }
    }
}
";
    let run = run_en(source, |hir, interner| {
        patch_jump_at(hir, interner, true, 0, &["i"]);
        patch_jump_at(hir, interner, false, 0, &["i"]);
    });
    assert!(run.error_ids().is_empty(), "{:?}", run.diagnostics);
    let loops = collect_loop_ids(&run.hir);
    let outer = loops[0];
    let inner = loops[1];
    let cfg = borrow_region_cfg::build_cfg(&run.hir).unwrap();

    let break_edge = cfg
        .edges()
        .iter()
        .find(|e| e.kind == borrow_region_cfg::CfgEdgeKind::Break)
        .expect("break edge");
    let continue_edge = cfg
        .edges()
        .iter()
        .find(|e| e.kind == borrow_region_cfg::CfgEdgeKind::Continue)
        .expect("continue edge");

    let break_target = &cfg.nodes()[break_edge.to.0];
    assert_eq!(break_target.location.hir_id, Some(outer));
    assert_ne!(break_target.location.hir_id, Some(inner));
    assert_eq!(break_target.kind, borrow_region_cfg::CfgNodeKind::Join);

    let continue_target = &cfg.nodes()[continue_edge.to.0];
    assert_eq!(continue_target.location.hir_id, Some(outer));
    assert_ne!(continue_target.location.hir_id, Some(inner));
    assert_eq!(
        continue_target.kind,
        borrow_region_cfg::CfgNodeKind::LoopHeader
    );
}

#[test]
fn borrow_region_cfg_rejects_unresolved_targeted_jump_without_panicking() {
    let source = r"
fn f(list<signed> xs) → void {
    let signed other ← 0
    for from xs at [i] let x {
        if x ≡ other { break }
    }
}
";
    let run = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["other"]);
    });
    assert!(run.has_error(DiagnosticId::TargetedControlUnknownCoordinate));
    let err = borrow_region_cfg::build_cfg(&run.hir).unwrap_err();
    assert!(matches!(
        err,
        borrow_region_cfg::CfgError::TransferOutsideLoop { .. }
    ));
}

#[test]
fn borrow_own_arg_detects_targeted_escape_from_inner_loop() {
    let source = r"
fn f(list<signed> xs, list<signed> ys) → void {
    for from xs at [i] let x {
        for from ys at [j] let y {
            if x ≡ y { break }
        }
    }
}
";
    let to_outer = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["i"]);
    });
    let outer_body = match &first_fn_body(&to_outer.hir).statements[0].kind {
        HirStatementKind::Expr(e) => match &e.kind {
            HirExpressionKind::For { body, .. } => body,
            _ => panic!("expected For"),
        },
        _ => panic!("expected loop stmt"),
    };
    assert!(
        borrow::own_arg::block_may_leave(outer_body),
        "outer-targeted break inside inner loop must count as leaving outer body"
    );

    let to_inner = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["j"]);
    });
    let outer_body_inner = match &first_fn_body(&to_inner.hir).statements[0].kind {
        HirStatementKind::Expr(e) => match &e.kind {
            HirExpressionKind::For { body, .. } => body,
            _ => panic!("expected For"),
        },
        _ => panic!("expected loop stmt"),
    };
    assert!(
        !borrow::own_arg::block_may_leave(outer_body_inner),
        "inner-targeted break inside inner loop must NOT count as leaving outer body"
    );
}

// ---------------------------------------------------------------------------
// 5. device_region boundary legality
// ---------------------------------------------------------------------------

#[test]
fn device_region_refuses_targeted_escape_from_inner_loop() {
    let source = r"
fn f(list<signed> xs, list<signed> ys) → void {
    for from xs at [outer] let x {
        do device {
            for from ys at [inner] let y {
                if x ≡ y { break }
            }
        }
    }
}
";
    let escaped = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["outer"]);
    });
    assert!(
        escaped.has_error(DiagnosticId::KernelBlockExitCrossesBoundary),
        "expected device_region exit refusal, got {:?}",
        escaped.diagnostics
    );

    let local = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["inner"]);
    });
    assert!(
        !local.has_error(DiagnosticId::KernelBlockExitCrossesBoundary),
        "inner-targeted break inside device region must be allowed: {:?}",
        local.diagnostics
    );
}

// ---------------------------------------------------------------------------
// 6. thread_independence & forbidden boundaries
// ---------------------------------------------------------------------------

#[test]
fn thread_lane_accepts_whole_atomic_continue_and_refuses_partial_or_break() {
    let source = r"
kernel k(tensor<i32, [2, 3]> grid, mut tensor<i32, [2, 3]> out) → void {
    for from grid at [r, c] thread lane let cell {
        for exclusive 2 at [k] let step {
            if step ≡ 0 { continue }
        }
        out[[r, c]] ← cell
    }
}
";
    let ok = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, false, &["r", "c"]);
    });
    assert!(ok.error_ids().is_empty(), "{:?}", ok.diagnostics);

    let partial = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, false, &["r"]);
    });
    assert!(
        partial.has_error(DiagnosticId::TargetedControlGroupMismatch),
        "{:?}",
        partial.diagnostics
    );

    let wrong_order = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, false, &["c", "r"]);
    });
    assert!(
        wrong_order.has_error(DiagnosticId::TargetedControlGroupMismatch),
        "{:?}",
        wrong_order.diagnostics
    );

    let brk_source = r"
kernel k(tensor<i32, [2, 3]> grid, mut tensor<i32, [2, 3]> out) → void {
    for from grid at [r, c] thread lane let cell {
        if cell ≡ 0 { break }
        out[[r, c]] ← cell
    }
}
";
    let brk = run_en(brk_source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["r", "c"]);
    });
    assert!(
        brk.has_error(DiagnosticId::BreakInThreadBody),
        "{:?}",
        brk.diagnostics
    );
}

#[test]
fn comma_head_thread_lane_uses_single_atomic_destination() {
    let source = r"
kernel k(tensor<i32, [2, 3]> grid, mut tensor<i32, [2, 3, 4]> out) → void {
    for from grid, exclusive 4 at [r, c, k] thread lane let cell, j {
        if j ≡ 0 { continue }
        out[[r, c, k]] ← cell + j
    }
}
";
    let ok = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, false, &["r", "c", "k"]);
    });
    assert!(ok.error_ids().is_empty(), "{:?}", ok.diagnostics);

    let partial_outer = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, false, &["r", "c"]);
    });
    assert!(
        partial_outer.has_error(DiagnosticId::TargetedControlGroupMismatch),
        "{:?}",
        partial_outer.diagnostics
    );

    let partial_inner = run_en(source, |hir, interner| {
        patch_all_jumps(hir, interner, false, &["k"]);
    });
    assert!(
        partial_inner.has_error(DiagnosticId::TargetedControlGroupMismatch),
        "{:?}",
        partial_inner.diagnostics
    );

    let brk_source = r"
kernel k(tensor<i32, [2, 3]> grid, mut tensor<i32, [2, 3, 4]> out) → void {
    for from grid, exclusive 4 at [r, c, k] thread lane let cell, j {
        if j ≡ 0 { break }
        out[[r, c, k]] ← cell + j
    }
}
";
    let brk = run_en(brk_source, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["r", "c", "k"]);
    });
    assert!(
        brk.has_error(DiagnosticId::BreakInThreadBody),
        "{:?}",
        brk.diagnostics
    );
}

#[test]
fn targeted_jump_crossing_boundaries_reports_e2035() {
    // 1. Escaping thread lane to outer sequential loop
    let lane_escape = r"
kernel k(tensor<i32, [4]> xs) → void {
    for exclusive 2 at [outer] let round {
        for from xs at [i] thread lane let v {
            if v ≡ round { continue }
        }
    }
}
";
    let r = run_en(lane_escape, |hir, interner| {
        patch_all_jumps(hir, interner, false, &["outer"]);
    });
    assert!(
        r.has_error(DiagnosticId::TargetedControlCrossesBoundary),
        "lane escape: {:?}",
        r.diagnostics
    );

    // 2. Escaping thread group
    let group_escape = r"
kernel k(tensor<f32, [2, 4]> src, mut tensor<f32, [2, 4]> dst) → void {
    for exclusive 2 at [outer] let round {
        for from src at [i] thread group {
            for from src at [j] thread lane {
                if round ≡ 0 { continue }
                dst[[i, j]] ← src[[i, j]]
            }
        }
    }
}
";
    let r = run_en(group_escape, |hir, interner| {
        patch_all_jumps(hir, interner, false, &["outer"]);
    });
    assert!(
        r.has_error(DiagnosticId::TargetedControlCrossesBoundary),
        "group escape: {:?}",
        r.diagnostics
    );

    // 3. Escaping closure
    let closure_escape = r"
fn f(list<signed> xs) → void {
    for from xs at [outer] let x {
        let () → void g ← fn() → void {
            break
        }
        g()
    }
}
";
    let r = run_en(closure_escape, |hir, interner| {
        patch_all_jumps(hir, interner, true, &["outer"]);
    });
    assert!(
        r.has_error(DiagnosticId::TargetedControlCrossesBoundary),
        "closure escape: {:?}",
        r.diagnostics
    );

    // Helper: inject a targeted `Break(Some(outer))` at the top of a boundary body
    // (simulating #177's parser bypassing lowering's bare-`rumpe` check).
    let inject_break_in_body = |hir: &mut HirModule, interner: &Interner, name: &str| {
        let target = find_target(hir, interner, &[name]);
        struct Injector {
            target: HirControlTarget,
            injected: bool,
        }
        impl HirVisitorMut for Injector {
            fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
                if !self.injected {
                    let body = match &mut expr.kind {
                        HirExpressionKind::Reduction {
                            body: Some(body), ..
                        }
                        | HirExpressionKind::Scan { body, .. }
                        | HirExpressionKind::Sort {
                            body: Some(body), ..
                        } => Some(body),
                        HirExpressionKind::CarriedReduce { nest, .. } => {
                            if let HirExpressionKind::For { body, .. } = &mut nest.kind {
                                Some(body)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(body) = body {
                        let span = body.span;
                        body.statements.insert(
                            0,
                            HirStatement {
                                id: HirId(950_001),
                                kind: HirStatementKind::Break(Some(self.target.clone())),
                                span,
                            },
                        );
                        self.injected = true;
                        return;
                    }
                }
                walk_expr_mut(self, expr);
            }
        }
        let mut inj = Injector {
            target,
            injected: false,
        };
        inj.visit_program_mut(hir);
        assert!(inj.injected, "did not find boundary body to inject into");
    };

    // 4. Escaping reduction
    let reduction_escape = r"
@ nucleum
functio f(tensor<f32, [33]> xs) → f32 {
    itera ab 0‥2 apud [outer] sit r {
        sit f32 s ← reducta via summa ex xs apud [i] filum lane sit v {
            redde v
        }
    }
    redde 0.0
}
";
    let r = run_la(reduction_escape, |hir, interner| {
        inject_break_in_body(hir, interner, "outer");
    });
    assert!(
        r.has_error(DiagnosticId::TargetedControlCrossesBoundary),
        "reduction escape: {:?}",
        r.diagnostics
    );

    // 5. Escaping carried reduce
    let carried_escape = r"
functio f(lista<signatus> xs) → signatus {
    itera ab 0‥2 apud [outer] sit r {
        sit signatus s ← reducta ex xs fer 0 ut acc sit v {
            redde acc + v
        }
    }
    redde 0
}
";
    let r = run_la(carried_escape, |hir, interner| {
        inject_break_in_body(hir, interner, "outer");
    });
    assert!(
        r.has_error(DiagnosticId::TargetedControlCrossesBoundary),
        "carried reduce escape: {:?}",
        r.diagnostics
    );

    // 6. Escaping scan
    let scan_escape = r"
@ nucleum
functio f(tensor<f32, [4]> xs, tensor<u8, [4]> keys) → tensor<f32, [4]> {
    itera ab 0‥2 apud [outer] sit r {
        sit tensor<f32, [4]> s ← scan via summa ex xs apud [i] pro keys[i] filum lane sit v {
            redde v
        }
    }
    redde xs
}
";
    let r = run_la(scan_escape, |hir, interner| {
        inject_break_in_body(hir, interner, "outer");
    });
    assert!(
        r.has_error(DiagnosticId::TargetedControlCrossesBoundary),
        "scan escape: {:?}",
        r.diagnostics
    );

    // 7. Escaping sort
    let sort_escape = r"
functio f(lista<signatus> xs) → vacuum {
    itera ab 0‥2 apud [outer] sit r {
        sit lista<signatus> s ← ordinata via ascendens ex xs sit v {
            redde v
        }
    }
}
";
    let r = run_la(sort_escape, |hir, interner| {
        inject_break_in_body(hir, interner, "outer");
    });
    assert!(
        r.has_error(DiagnosticId::TargetedControlCrossesBoundary),
        "sort escape: {:?}",
        r.diagnostics
    );

    // 8. Escaping nested thread lane to outer thread lane
    let nested_lane_escape = r"
kernel k(tensor<i32, [2]> xs, tensor<i32, [3]> ys) → void {
    for from xs at [i] thread lane let x {
        for from ys at [j] thread lane let y {
            if x ≡ y { continue }
        }
    }
}
";
    let r = run_en(nested_lane_escape, |hir, interner| {
        patch_all_jumps(hir, interner, false, &["i"]);
    });
    assert!(
        r.has_error(DiagnosticId::TargetedControlCrossesBoundary),
        "nested lane escape: {:?}",
        r.diagnostics
    );
}
