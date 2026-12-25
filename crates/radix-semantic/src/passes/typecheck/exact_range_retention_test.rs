//! Retention of exact host integer intervals on `ShapeObligationTable` (#2605).

use super::super::test_support;
use handroll::Magnus;
use radix_hir::{
    DefId, HirBinOp, HirExpression, HirExpressionKind, HirId, HirItemKind, HirStatementKind,
};
use radix_target::Target;
use radix_types::numeric_range::ExactRange;

fn exact_range(lo: i128, hi: i128) -> ExactRange {
    ExactRange {
        lo: Magnus::from(lo),
        hi: Magnus::from(hi),
    }
}

fn find_local(
    fixture: &test_support::AnalyzedFixture,
    fn_name: Option<&str>,
    name: &str,
) -> (DefId, HirId) {
    let hir = fixture.result.hir.as_ref().expect("typed HIR");
    let body = match fn_name {
        None => hir.entry.as_ref().expect("entry"),
        Some(target) => hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Function(f) if fixture.interner.resolve(f.name) == target => {
                    f.body.as_ref()
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("function `{target}` not found")),
    };
    body.statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) if fixture.interner.resolve(local.name) == name => {
                let init = local.init.as_ref().expect("local initializer");
                Some((local.def_id, init.id))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("local `{name}` not found"))
}

fn find_return_expr<'a>(
    fixture: &'a test_support::AnalyzedFixture,
    fn_name: &str,
) -> &'a HirExpression {
    let hir = fixture.result.hir.as_ref().expect("typed HIR");
    let body = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if fixture.interner.resolve(f.name) == fn_name => {
                f.body.as_ref()
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("function `{fn_name}` not found"));
    let mut expr = body
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Return(Some(expr)) => Some(expr),
            _ => None,
        })
        .unwrap_or_else(|| panic!("return expression in `{fn_name}` not found"));
    // Implicit trapping store conversions wrap the widened arithmetic expression.
    while let HirExpressionKind::Conversion {
        source,
        implicit: Some(_),
        ..
    } = &expr.kind
    {
        expr = source;
    }
    expr
}

#[test]
fn exact_host_expr_and_local_intervals_survive_analysis() {
    let source = r#"
incipit {
    sit signatus a ← 1
    sit signatus b ← 2
    sit _ t ← a * 3
    sit _ s ← (a * 3) + (b * 5)
}
"#;
    let i64_min = i128::from(i64::MIN);
    let i64_max = i128::from(i64::MAX);
    let expected_mul3 = exact_range(i64_min * 3, i64_max * 3);

    for target in [Target::MirClif, Target::HirRust] {
        let fixture = test_support::analyze_source_for_target_la(source, target);
        assert!(
            fixture.result.is_ok(),
            "diagnostics: {:?}",
            fixture.result.diagnostics
        );

        let (t_def, t_init_id) = find_local(&fixture, None, "t");
        let (_, s_init_id) = find_local(&fixture, None, "s");
        let table = &fixture.result.shape_obligations;

        assert_eq!(
            table.exact_host_exprs.get(&t_init_id),
            Some(&exact_range(3, 3)),
            "target={target:?}"
        );
        assert_eq!(
            table.exact_host_locals.get(&t_def),
            Some(&expected_mul3),
            "target={target:?}"
        );
        assert_eq!(
            table.exact_host_exprs.get(&s_init_id),
            Some(&exact_range(13, 13)),
            "target={target:?}"
        );
    }
}

#[test]
fn exact_host_intervals_retained_across_multiple_functions() {
    let source = r#"
functio first(signatus a) → signatus {
    sit _ t ← a * 3
    redde t
}

functio second(signatus a, signatus b) → signatus {
    redde (a * 3) + (b * 5)
}

incipit {
    sit signatus x ← 1
    sit _ y ← x * 7
}
"#;
    let i64_min = i128::from(i64::MIN);
    let i64_max = i128::from(i64::MAX);
    let expected_mul3 = exact_range(i64_min * 3, i64_max * 3);
    let expected_mul5 = exact_range(i64_min * 5, i64_max * 5);
    let expected_sum = exact_range(i64_min * 8, i64_max * 8);
    let expected_mul7 = exact_range(i64_min * 7, i64_max * 7);

    let fixture = test_support::analyze_source_for_target_la(source, Target::MirClif);
    assert!(
        fixture.result.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );

    let table = &fixture.result.shape_obligations;
    let (first_t_def, first_t_init) = find_local(&fixture, Some("first"), "t");
    assert_eq!(
        table.exact_host_exprs.get(&first_t_init),
        Some(&expected_mul3)
    );
    assert_eq!(
        table.exact_host_locals.get(&first_t_def),
        Some(&expected_mul3)
    );

    let ret_expr = find_return_expr(&fixture, "second");
    assert_eq!(
        table.exact_host_exprs.get(&ret_expr.id),
        Some(&expected_sum)
    );
    if let HirExpressionKind::Binary(HirBinOp::Add, lhs, rhs) = &ret_expr.kind {
        assert_eq!(table.exact_host_exprs.get(&lhs.id), Some(&expected_mul3));
        assert_eq!(table.exact_host_exprs.get(&rhs.id), Some(&expected_mul5));
    } else {
        panic!(
            "expected addition return expression, got {:?}",
            ret_expr.kind
        );
    }

    let (entry_y_def, entry_y_init) = find_local(&fixture, None, "y");
    assert_eq!(
        table.exact_host_exprs.get(&entry_y_init),
        Some(&exact_range(7, 7))
    );
    assert_eq!(
        table.exact_host_locals.get(&entry_y_def),
        Some(&expected_mul7)
    );
}

fn find_fn<'a>(
    fixture: &'a test_support::AnalyzedFixture,
    name: &str,
) -> (DefId, &'a radix_hir::HirFunction) {
    let hir = fixture.result.hir.as_ref().expect("typed HIR");
    hir.items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if fixture.interner.resolve(f.name) == name => {
                Some((item.def_id, f.as_ref()))
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("function `{name}` not found"))
}

fn path_reads_in_fn(
    fixture: &test_support::AnalyzedFixture,
    fn_name: &str,
    binding: &str,
) -> Vec<HirId> {
    let (_, func) = find_fn(fixture, fn_name);
    let mut target_defs = handroll::FxHashSet::default();
    for param in &func.params {
        if fixture.interner.resolve(param.name) == binding {
            target_defs.insert(param.def_id);
        }
    }
    path_reads_in_body(
        fixture,
        func.body.as_ref().expect("function body"),
        binding,
        &mut target_defs,
    )
}

fn path_reads_in_body(
    fixture: &test_support::AnalyzedFixture,
    body: &radix_hir::HirBlock,
    binding: &str,
    target_defs: &mut handroll::FxHashSet<DefId>,
) -> Vec<HirId> {
    use radix_hir::visit::{HirVisitor, walk_expr, walk_stmt};
    struct Reads<'a> {
        fixture: &'a test_support::AnalyzedFixture,
        binding: &'a str,
        target_defs: &'a mut handroll::FxHashSet<DefId>,
        ids: Vec<HirId>,
    }
    impl HirVisitor for Reads<'_> {
        fn visit_stmt(&mut self, stmt: &radix_hir::HirStatement) {
            if let HirStatementKind::Local(local) = &stmt.kind
                && self.fixture.interner.resolve(local.name) == self.binding
            {
                self.target_defs.insert(local.def_id);
            }
            walk_stmt(self, stmt);
        }

        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::For {
                    binding,
                    binding_name,
                    coordinates,
                    ..
                } => {
                    if self.fixture.interner.resolve(*binding_name) == self.binding {
                        self.target_defs.insert(*binding);
                    }
                    for (def_id, sym) in coordinates {
                        if self.fixture.interner.resolve(*sym) == self.binding {
                            self.target_defs.insert(*def_id);
                        }
                    }
                }
                HirExpressionKind::Path(def_id) if self.target_defs.contains(def_id) => {
                    self.ids.push(expr.id);
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut scan = Reads {
        fixture,
        binding,
        target_defs,
        ids: Vec::new(),
    };
    scan.visit_block(body);
    scan.ids
}

#[test]
fn flow_refined_div_guard_scopes_lower_bound_to_branch() {
    let source = r#"
functio safe_div(signatus x, signatus d) → signatus {
    varia signatus out ← d
    si d ≻ 0 {
        out ← x / d
    }
    redde out + d
}
"#;
    let fixture = test_support::analyze_source_for_target_la(source, Target::MirClif);
    assert!(
        fixture.result.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );

    let table = &fixture.result.shape_obligations;
    let d_reads = path_reads_in_fn(&fixture, "safe_div", "d");
    // Read order: (0) `out ← d`, (1) guard `d ≻ 0`, (2) `x / d`, (3) `out + d`.
    assert_eq!(d_reads.len(), 4, "unexpected reads of `d`: {d_reads:?}");
    let expected = exact_range(1, i128::from(i64::MAX));
    assert_eq!(table.exact_host_exprs.get(&d_reads[0]), None);
    assert_eq!(table.exact_host_exprs.get(&d_reads[1]), None);
    assert_eq!(table.exact_host_exprs.get(&d_reads[2]), Some(&expected));
    assert_eq!(table.exact_host_exprs.get(&d_reads[3]), None);
}

#[test]
fn flow_refined_shift_guard_records_closed_interval() {
    let source = r#"
functio bounded_shift(signatus x, signatus k) → signatus {
    varia signatus out ← 0
    si k ≽ 0 et k ≺ 32 {
        out ← x ⇒ k
    }
    redde out + k
}
"#;
    let fixture = test_support::analyze_source_for_target_la(source, Target::MirClif);
    assert!(
        fixture.result.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );

    let table = &fixture.result.shape_obligations;
    let k_reads = path_reads_in_fn(&fixture, "bounded_shift", "k");
    // Read order: (0) `k ≽ 0`, (1) `k ≺ 32`, (2) `x ≫ k`, (3) `out + k`.
    assert_eq!(k_reads.len(), 4, "unexpected reads of `k`: {k_reads:?}");
    assert_eq!(
        table.exact_host_exprs.get(&k_reads[2]),
        Some(&exact_range(0, 31))
    );
    assert_eq!(table.exact_host_exprs.get(&k_reads[3]), None);
}

#[test]
fn flow_refined_mutable_guard_does_not_leak_past_mutation() {
    let source = r#"
functio guarded_mut(signatus x, signatus init) → signatus {
    varia signatus d ← init
    varia signatus q ← 0
    si d ≻ 0 {
        q ← x / d
        d ← 0
        q ← q + d
        d ← init
        q ← q + d
    }
    redde q
}
"#;
    let fixture = test_support::analyze_source_for_target_la(source, Target::MirClif);
    assert!(
        fixture.result.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );

    let table = &fixture.result.shape_obligations;
    let d_reads = path_reads_in_fn(&fixture, "guarded_mut", "d");
    // Read/path order: (0) guard `d ≻ 0`, (1) `x / d`, (2) LHS of `d ← 0`,
    // (3) `q + d` after `d ← 0`, (4) LHS of `d ← init`, (5) `q + d` after `d ← init`.
    assert_eq!(d_reads.len(), 6, "unexpected reads of `d`: {d_reads:?}");
    assert_eq!(
        table.exact_host_exprs.get(&d_reads[1]),
        Some(&exact_range(1, i128::from(i64::MAX)))
    );
    assert_ne!(
        table.exact_host_exprs.get(&d_reads[3]),
        Some(&exact_range(1, i128::from(i64::MAX)))
    );
    assert_eq!(table.exact_host_exprs.get(&d_reads[5]), None);
}

#[test]
fn flow_refined_bounded_range_loop_counter_records_interval() {
    let source = r#"
functio sum_16() → signatus {
    varia signatus total ← 0
    itera ab 0‥16 sit i {
        total ← total + i
    }
    redde total
}
"#;
    let fixture = test_support::analyze_source_for_target_la(source, Target::MirClif);
    assert!(
        fixture.result.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );

    let table = &fixture.result.shape_obligations;
    let i_reads = path_reads_in_fn(&fixture, "sum_16", "i");
    assert_eq!(i_reads.len(), 1, "unexpected reads of `i`: {i_reads:?}");
    assert_eq!(
        table.exact_host_exprs.get(&i_reads[0]),
        Some(&exact_range(0, 15))
    );
}

#[test]
fn flow_refined_fails_closed_on_contradiction_and_unbounded_inf() {
    let source = r#"
functio contradictory(signatus d) → signatus {
    si d ≻ 10 et d ≺ 5 {
        redde d
    }
    redde 0
}

functio unbounded(inf n) → inf {
    si n ≻ 0 {
        redde n
    }
    redde 0
}
"#;
    let fixture = test_support::analyze_source_for_target_la(source, Target::MirClif);
    assert!(
        fixture.result.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );

    let table = &fixture.result.shape_obligations;
    let d_reads = path_reads_in_fn(&fixture, "contradictory", "d");
    assert_eq!(d_reads.len(), 3, "unexpected reads of `d`: {d_reads:?}");
    assert_eq!(table.exact_host_exprs.get(&d_reads[2]), None);

    let n_reads = path_reads_in_fn(&fixture, "unbounded", "n");
    assert_eq!(n_reads.len(), 2, "unexpected reads of `n`: {n_reads:?}");
    assert_eq!(table.exact_host_exprs.get(&n_reads[1]), None);
}

#[test]
fn device_helper_specialization_remaps_exact_host_exprs() {
    use crate::passes::device_helper_specialize::{
        SpecializeContext, SpecializeTables, specialize_for_host_widen,
    };
    use handroll::FxHashSet;

    let source = r#"
functio shared(f32 hi) → f32 ∴ (hi * hi) / hi

@ publica
nucleum k(tf32[1] xs, varia tf32[1] o) → vacuum {
    itera ex xs apud [i] filum lane sit x { o[[i]] ← shared(x) }
}

incipit {
    sit f32 hi ← 1.0e20
    sit f32 h ← shared(hi)
    sit tf32[1] xs ↤ [hi]
    varia tf32[1] o ← tf32[1] {}
    k(xs, varia o)
    nota h
}
"#;
    let mut config = crate::PassConfig::base();
    config.infer_kernel_helpers = true;
    let mut fixture = test_support::analyze_source_with_config_la(source, config);
    assert!(
        fixture.result.success(),
        "analysis failed: {:?}",
        fixture.result.diagnostics
    );

    let (helper_id, _) = find_fn(&fixture, "shared");
    let orig_hi_reads = path_reads_in_fn(&fixture, "shared", "hi");
    assert_eq!(
        orig_hi_reads.len(),
        3,
        "unexpected reads of `hi`: {orig_hi_reads:?}"
    );
    let orig_expr_id = orig_hi_reads[2];
    let expected = exact_range(1, i128::from(i64::MAX));
    fixture
        .result
        .shape_obligations
        .exact_host_exprs
        .insert(orig_expr_id, expected.clone());

    let empty = FxHashSet::default();
    let eligible_helpers = fixture.result.kernel_eligibility.eligible_helpers();
    let hir = fixture.result.hir.as_mut().expect("typed HIR");
    let spec = specialize_for_host_widen(
        &mut SpecializeTables {
            hir,
            types: &fixture.result.types,
            interner: &mut fixture.interner,
            kernel_eligibility: &mut fixture.result.kernel_eligibility,
            shape_obligations: Some(&mut fixture.result.shape_obligations),
            tensor_edge_policies: Some(&mut fixture.result.tensor_edge_policies),
            provenance: None,
        },
        &SpecializeContext {
            device_roots: &empty,
            external_device_helpers: &empty,
            eligible_helpers: &eligible_helpers,
            external_host_roots: &empty,
            force_clone_seeds: &empty,
            preserve_entryless_helpers: true,
        },
    );

    let dev_helper_id = spec
        .clones
        .iter()
        .find_map(|&(orig, dev)| (orig == helper_id).then_some(dev))
        .expect("expected cloned device helper");
    assert_ne!(dev_helper_id, helper_id);

    let dev_fn = fixture
        .result
        .hir
        .as_ref()
        .expect("typed HIR")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if item.def_id == dev_helper_id => Some(f.as_ref()),
            _ => None,
        })
        .expect("cloned device helper");
    let mut dev_defs = FxHashSet::default();
    for param in &dev_fn.params {
        if fixture.interner.resolve(param.name) == "hi" {
            dev_defs.insert(param.def_id);
        }
    }
    let dev_hi_reads = path_reads_in_body(
        &fixture,
        dev_fn.body.as_ref().expect("cloned device helper body"),
        "hi",
        &mut dev_defs,
    );
    assert_eq!(
        dev_hi_reads.len(),
        3,
        "unexpected device reads: {dev_hi_reads:?}"
    );
    let dev_expr_id = dev_hi_reads[2];
    assert_ne!(dev_expr_id, orig_expr_id);
    assert_eq!(
        fixture
            .result
            .shape_obligations
            .exact_host_exprs
            .get(&dev_expr_id),
        Some(&expected)
    );
}

fn find_binary_exprs_in_fn(
    fixture: &test_support::AnalyzedFixture,
    fn_name: &str,
    target_op: HirBinOp,
) -> Vec<HirId> {
    use radix_hir::visit::{HirVisitor, walk_expr};
    struct Scan {
        target_op: HirBinOp,
        ids: Vec<HirId>,
    }
    impl HirVisitor for Scan {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Binary(op, _, _) = &expr.kind
                && *op == self.target_op
            {
                self.ids.push(expr.id);
            }
            walk_expr(self, expr);
        }
    }
    let (_, func) = find_fn(fixture, fn_name);
    let mut scan = Scan {
        target_op,
        ids: Vec::new(),
    };
    scan.visit_block(func.body.as_ref().expect("function body"));
    scan.ids
}

#[test]
fn flow_refined_div_mod_sub_add_retain_exact_binary_intervals() {
    let source = r#"
functio div_pos(signatus x, signatus d) → signatus {
    si d ≻ 0 {
        redde x / d
    }
    redde 0
}

functio mod_bounded(signatus x, signatus d) → signatus {
    si d ≻ 0 et d ≼ 100 {
        redde x % d
    }
    redde 0
}

functio sub_bounded(signatus a, signatus b) → signatus {
    si a ≽ 0 et a ≼ 10 et b ≽ 0 et b ≼ 10 {
        redde a - b
    }
    redde 0
}

functio add_partial(signatus a, signatus b) → signatus {
    si a ≽ 0 et a ≼ 10 {
        redde a + b
    }
    redde 0
}

functio nested_sub_div(signatus a, signatus b, signatus d) → signatus {
    si a ≽ 0 et a ≼ 10 et b ≽ 0 et b ≼ 10 et d ≻ 0 {
        redde (a - b) / d
    }
    redde 0
}
"#;
    let i64_min = i128::from(i64::MIN);
    let i64_max = i128::from(i64::MAX);

    let fixture = test_support::analyze_source_for_target_la(source, Target::MirClif);
    assert!(
        fixture.result.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
    let table = &fixture.result.shape_obligations;

    let divs = find_binary_exprs_in_fn(&fixture, "div_pos", HirBinOp::Div);
    assert_eq!(divs.len(), 1, "expected one div in div_pos: {divs:?}");
    assert_eq!(
        table.exact_host_exprs.get(&divs[0]),
        Some(&exact_range(i64_min, i64_max))
    );

    let mods = find_binary_exprs_in_fn(&fixture, "mod_bounded", HirBinOp::Mod);
    assert_eq!(mods.len(), 1, "expected one mod in mod_bounded: {mods:?}");
    assert_eq!(
        table.exact_host_exprs.get(&mods[0]),
        Some(&exact_range(0, 99))
    );

    let subs = find_binary_exprs_in_fn(&fixture, "sub_bounded", HirBinOp::Sub);
    assert_eq!(subs.len(), 1, "expected one sub in sub_bounded: {subs:?}");
    assert_eq!(
        table.exact_host_exprs.get(&subs[0]),
        Some(&exact_range(-10, 10))
    );

    let adds = find_binary_exprs_in_fn(&fixture, "add_partial", HirBinOp::Add);
    assert_eq!(adds.len(), 1, "expected one add in add_partial: {adds:?}");
    assert_eq!(
        table.exact_host_exprs.get(&adds[0]),
        Some(&exact_range(i64_min, i64_max + 10))
    );

    let nested_divs = find_binary_exprs_in_fn(&fixture, "nested_sub_div", HirBinOp::Div);
    assert_eq!(nested_divs.len(), 1, "expected one div in nested_sub_div");
    assert_eq!(
        table.exact_host_exprs.get(&nested_divs[0]),
        Some(&exact_range(-10, 10))
    );
}

#[test]
fn unguarded_div_and_policy_words_fail_closed() {
    let source = r#"
functio div_unguarded(signatus x, signatus d) → signatus {
    redde x / d
}

functio wrap_sub(modulus<i8> a, modulus<i8> b) → modulus<i8> {
    si a ≽ 0 et a ≼ 10 et b ≽ 0 et b ≼ 10 {
        redde a - b
    }
    redde 0
}

functio wrap_div(modulus<i8> x, modulus<i8> d) → modulus<i8> {
    si d ≻ 0 {
        redde x / d
    }
    redde 0
}

functio wrap_mod(modulus<i8> x, modulus<i8> d) → modulus<i8> {
    si d ≻ 0 et d ≼ 10 {
        redde x % d
    }
    redde 0
}

functio sat_sub(saturatus<i8> a, saturatus<i8> b) → saturatus<i8> {
    si a ≽ 0 et a ≼ 10 et b ≽ 0 et b ≼ 10 {
        redde a - b
    }
    redde 0
}

functio sat_div(saturatus<i8> x, saturatus<i8> d) → saturatus<i8> {
    si d ≻ 0 {
        redde x / d
    }
    redde 0
}
"#;
    let i64_min = i128::from(i64::MIN);
    let i64_max = i128::from(i64::MAX);

    let fixture = test_support::analyze_source_for_target_la(source, Target::MirClif);
    assert!(
        fixture.result.is_ok(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
    let table = &fixture.result.shape_obligations;

    // Unguarded `x / d` can evaluate `i64::MIN / -1` = `2^63`, so it must NOT
    // retain a tightened `[i64::MIN, i64::MAX]` bound.
    let unguarded = find_binary_exprs_in_fn(&fixture, "div_unguarded", HirBinOp::Div);
    assert_eq!(unguarded.len(), 1);
    if let Some(range) = table.exact_host_exprs.get(&unguarded[0]) {
        assert!(
            range.hi > Magnus::from(i64_max) || range.lo < Magnus::from(i64_min),
            "unguarded div unexpectedly tightened to {range:?}"
        );
    }

    // Policy-word arithmetic widens to a plain carrier where `exact_host_exprs`
    // may still record unrefined operand-width estimates (`[-255, 255]` for
    // `i8 - i8`, `[-128, 128]` for `i8 / i8`, `[-127, 126]` for `i8 % i8`).
    // Verify `flow_expr_ranges` did NOT flow-tighten any of these operations.
    for (fn_name, op, tight_lo, tight_hi) in [
        ("wrap_sub", HirBinOp::Sub, -10_i128, 10_i128),
        ("sat_sub", HirBinOp::Sub, -10_i128, 10_i128),
        ("wrap_div", HirBinOp::Div, -128_i128, 127_i128),
        ("sat_div", HirBinOp::Div, -128_i128, 127_i128),
        ("wrap_mod", HirBinOp::Mod, 0_i128, 9_i128),
    ] {
        let ids = find_binary_exprs_in_fn(&fixture, fn_name, op);
        assert_eq!(ids.len(), 1, "expected one op in {fn_name}");
        if let Some(range) = table.exact_host_exprs.get(&ids[0]) {
            assert!(
                range.lo < Magnus::from(tight_lo) || range.hi > Magnus::from(tight_hi),
                "{fn_name} unexpectedly flow-tightened to {range:?} (within [{tight_lo}, {tight_hi}])"
            );
        }
    }
}

#[test]
fn eval_binary_i128_interval_handles_signs_overflow_and_invalid_bounds() {
    use super::flow_expr_range::eval_binary_i128_interval;

    assert_eq!(
        eval_binary_i128_interval(HirBinOp::Sub, 0, 10, 0, 10),
        Some((-10, 10))
    );
    assert_eq!(
        eval_binary_i128_interval(HirBinOp::Div, -7, -1, 2, 3),
        Some((-4, -1))
    );
    assert_eq!(
        eval_binary_i128_interval(
            HirBinOp::Div,
            i128::from(i64::MIN),
            i128::from(i64::MAX),
            1,
            i128::from(i64::MAX)
        ),
        Some((i128::from(i64::MIN), i128::from(i64::MAX)))
    );
    assert_eq!(
        eval_binary_i128_interval(HirBinOp::Mod, -100, 100, 1, 100),
        Some((0, 99))
    );
    assert_eq!(
        eval_binary_i128_interval(HirBinOp::Mod, 0, 10, 1, 1),
        Some((0, 0))
    );
    // Non-positive divisors fail closed.
    assert_eq!(
        eval_binary_i128_interval(HirBinOp::Div, -10, 10, 0, 5),
        None
    );
    assert_eq!(
        eval_binary_i128_interval(HirBinOp::Div, -10, 10, -5, -1),
        None
    );
    assert_eq!(
        eval_binary_i128_interval(HirBinOp::Mod, -10, 10, 0, 5),
        None
    );
    // Empty bounds and i128 overflow fail closed.
    assert_eq!(eval_binary_i128_interval(HirBinOp::Sub, 5, 1, 0, 1), None);
    assert_eq!(
        eval_binary_i128_interval(HirBinOp::Sub, i128::MIN, 0, 1, 2),
        None
    );
    assert_eq!(
        eval_binary_i128_interval(HirBinOp::Add, i128::MAX, i128::MAX, 1, 2),
        None
    );
    assert_eq!(
        eval_binary_i128_interval(HirBinOp::Mul, i128::MAX, i128::MAX, 2, 2),
        None
    );
}
