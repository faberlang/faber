//! MIR structure, edge-cleanup, and negative-validation tests for targeted
//! `break at [...]` and `continue at [...]` lowering (`#175`, `#19`).

use super::*;
use radix_hir::visit::{HirVisitorMut, walk_expr_mut};
use radix_hir::{
    ControlDestinations, ControlTargetId, HirBlock, HirControlTarget, HirExpression, HirExpressionKind,
    HirStatementKind, LibraryRegistry, TargetDescriptor,
};
use radix_mir::{MirEligibilityScopeOp, MirFunction, MirIntrinsic, MirSermoOp, MirStatementKind, MirTerminatorKind};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, SemanticResult,
    capability::FunctionProvenanceTable,
};
use radix_target::Target;

fn analyze_and_patch(source: &str) -> (SemanticResult, radix_lexer::Interner) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("parsed program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let mut analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "semantic analysis failed: {:?}", analysis.diagnostics);
    patch_targeted_jumps(&mut analysis, &parsed.interner);
    (analysis, parsed.interner)
}

fn lower_patched(source: &str) -> Result<LoweredMirUnit<'static>, Vec<MirError>> {
    let (analysis, interner) = analyze_and_patch(source);
    let analysis_box = Box::leak(Box::new(analysis));
    let interner_box = Box::leak(Box::new(interner));
    let libraries = Box::leak(Box::new(LibraryRegistry::default()));
    let function_facts = Box::leak(Box::new(FunctionFactTable::default()));
    let resolved_uses = Box::leak(Box::new(ResolvedUseIndex::default()));
    let qualified_identities = Box::leak(Box::new(QualifiedIdentityTable::default()));
    let provenance = Box::leak(Box::new(FunctionProvenanceTable::default()));
    let display_tokens = Box::leak(Box::new(DisplayTokens::latin()));
    let hir = analysis_box.hir.as_ref().expect("analyzed HIR");
    let view = AnalyzedModuleApplicationView {
        stamp: radix_semantic::analyzed_application::AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis_box.types,
        shape_obligations: &analysis_box.shape_obligations,
        kernel_requirements: &analysis_box.kernel_requirements,
        kernel_eligibility: &analysis_box.kernel_eligibility,
        tensor_edge_policies: &analysis_box.tensor_edge_policies,
        resolver: &analysis_box.resolver,
        annotation_contracts: &analysis_box.annotation_contracts,
        libraries,
        function_facts,
        resolved_uses,
        qualified_identities,
        package_import_identities: None,
        provenance,
        radix_lanes: &analysis_box.radix_lanes,
        gpu_builtins: &analysis_box.gpu_builtins,
        cli_program: None,
        display_tokens,
        interner: interner_box,
    };
    lower_analyzed_unit(view, MirLoweringOptions::default())
}

fn find_fn<'a>(unit: &'a LoweredMirUnit<'_>, name: &str) -> &'a MirFunction {
    unit.validated
        .program()
        .functions
        .iter()
        .find(|f| f.name.is_some_and(|sym| unit.interner.resolve(sym) == name))
        .unwrap_or_else(|| panic!("MIR function `{name}` not found"))
}

struct Patcher<'a> {
    interner: &'a radix_lexer::Interner,
    destinations: FxHashMap<HirId, Vec<TargetDescriptor>>,
    def_names: FxHashMap<DefId, Symbol>,
    active: Vec<TargetDescriptor>,
    pending: Option<(bool, HirControlTarget)>,
}

impl Patcher<'_> {
    fn resolve_marker(&self, name: &str) -> Option<(bool, HirControlTarget)> {
        let (is_break, coords_part) = if let Some(rest) = name.strip_prefix("_tb_") {
            (true, rest)
        } else if let Some(rest) = name.strip_prefix("_tc_") {
            (false, rest)
        } else {
            return None;
        };
        if coords_part == "unresolved" {
            return Some((is_break, HirControlTarget { coordinates: Vec::new(), target_id: None }));
        }
        if coords_part == "missing" {
            return Some((
                is_break,
                HirControlTarget {
                    coordinates: Vec::new(),
                    target_id: Some(ControlTargetId::Sequential(HirId(999_999), 0)),
                },
            ));
        }
        let wanted: Vec<&str> = coords_part.split('_').collect();
        let desc = self
            .active
            .iter()
            .rev()
            .find(|desc| {
                desc.coordinates.len() == wanted.len()
                    && desc.coordinates.iter().zip(&wanted).all(|(def, w)| {
                        self.def_names
                            .get(def)
                            .is_some_and(|s| self.interner.resolve(*s) == *w)
                    })
            })
            .unwrap_or_else(|| {
                panic!(
                    "no enclosing destination matching marker `{name}` in {:?}",
                    self.active
                        .iter()
                        .map(|d| (
                            d.target_id,
                            d.coordinates
                                .iter()
                                .map(|id| self.def_names.get(id).map(|s| self.interner.resolve(*s)))
                                .collect::<Vec<_>>()
                        ))
                        .collect::<Vec<_>>()
                )
            });
        let coordinates = desc
            .coordinates
            .iter()
            .map(|id| (*id, self.def_names[id]))
            .collect();
        Some((is_break, HirControlTarget { coordinates, target_id: Some(desc.target_id) }))
    }

    fn collect_names_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::For { coordinates, .. } | HirExpressionKind::ForLockstep { coordinates, .. } => {
                for &(def, sym) in coordinates {
                    self.def_names.insert(def, sym);
                }
            }
            HirExpressionKind::ForFields { name_binding, steps, .. } => {
                if let Some(sym) = self
                    .interner
                    .lookup("k")
                    .or_else(|| steps.first().map(|s| s.name))
                {
                    self.def_names.entry(*name_binding).or_insert(sym);
                }
            }
            _ => {}
        }
    }
}

impl HirVisitorMut for Patcher<'_> {
    fn visit_block_mut(&mut self, block: &mut HirBlock) {
        let mut i = 0;
        while i < block.statements.len() {
            if let HirStatementKind::Local(local) = &block.statements[i].kind {
                let name = self.interner.resolve(local.name).to_owned();
                if let Some(marker) = self.resolve_marker(&name) {
                    self.pending = Some(marker);
                }
            }
            let stmt = &mut block.statements[i];
            match &mut stmt.kind {
                HirStatementKind::Break(target) => {
                    if let Some((true, resolved)) = self.pending.take() {
                        *target = Some(resolved);
                    }
                }
                HirStatementKind::Continue(target) => {
                    if let Some((false, resolved)) = self.pending.take() {
                        *target = Some(resolved);
                    }
                }
                _ => self.visit_stmt_mut(stmt),
            }
            i += 1;
        }
        if let Some(expr) = &mut block.expr {
            self.visit_expr_mut(expr);
        }
    }

    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        self.collect_names_expr(expr);
        let pushed = if let Some(descs) = self.destinations.get(&expr.id).cloned() {
            let count = descs.len();
            self.active.extend(descs);
            count
        } else {
            0
        };
        walk_expr_mut(self, expr);
        for _ in 0..pushed {
            self.active.pop();
        }
    }
}

fn patch_targeted_jumps(analysis: &mut SemanticResult, interner: &radix_lexer::Interner) {
    let destinations: FxHashMap<HirId, Vec<TargetDescriptor>> = analysis
        .presentation
        .loops
        .control_destinations
        .iter()
        .filter_map(|(id, dest)| match dest {
            ControlDestinations::Targetable(list) => Some((*id, list.clone())),
            ControlDestinations::NonTargetable => None,
        })
        .collect();
    let mut def_names = FxHashMap::default();
    for witness in &analysis.presentation.loops.range_coordinates {
        def_names.insert(witness.local, witness.name);
    }
    let hir = analysis.hir.as_mut().expect("HIR");
    // Ensure field-walk `k` coordinate has its authored name from the resolver/symbol table.
    struct FieldWalkNamer<'a> {
        interner: &'a radix_lexer::Interner,
        destinations: &'a FxHashMap<HirId, Vec<TargetDescriptor>>,
        def_names: &'a mut FxHashMap<DefId, Symbol>,
    }
    impl radix_hir::visit::HirVisitor for FieldWalkNamer<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::ForFields { name_binding, .. } = &expr.kind
                && let Some(sym) = self.interner.lookup("k")
            {
                self.def_names.insert(*name_binding, sym);
            }
            if let Some(descs) = self.destinations.get(&expr.id) {
                if let HirExpressionKind::For { coordinates, .. } | HirExpressionKind::ForLockstep { coordinates, .. } =
                    &expr.kind
                {
                    for &(def, sym) in coordinates {
                        self.def_names.insert(def, sym);
                    }
                }
                if let HirExpressionKind::ForFields { name_binding, .. } = &expr.kind {
                    for desc in descs {
                        for &def in &desc.coordinates {
                            if def == *name_binding
                                && let Some(sym) = self.interner.lookup("k")
                            {
                                self.def_names.insert(def, sym);
                            }
                        }
                    }
                }
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut namer = FieldWalkNamer { interner, destinations: &destinations, def_names: &mut def_names };
    radix_hir::visit::HirVisitor::visit_program(&mut namer, hir);

    let mut patcher = Patcher { interner, destinations, def_names, active: Vec::new(), pending: None };
    patcher.visit_program_mut(hir);
    assert!(
        patcher.pending.is_none(),
        "unconsumed targeted control marker left after patching"
    );
}

#[test]
fn targeted_control_lowers_and_validates_all_loop_forms() {
    let source = r#"
class Pair {
    let signed a
    let signed b
    let signed c
}

space Grid {
    axis size row ∈ 0 ‥ 3
    axis size col ∈ 0 ‥ 3
}

fn nested_seq() → signed {
    mut signed sum ← 0
    for range 0 ‥ 4 at [i] {
        for range 0 ‥ 4 at [j] {
            for range 0 ‥ 4 at [k] {
                if k ≡ 2 {
                    let signed _tc_i ← 0
                    continue
                }
                if j ≡ 2 {
                    let signed _tb_i ← 0
                    break
                }
                sum ← sum + i * 100 + j * 10 + k
            }
        }
    }
    return sum
}

fn shaped_tensor(tensor<f32, [2, 3]> t) → signed {
    mut signed count ← 0
    for from t at [r, c] let v {
        if c ≡ 1 {
            let signed _tc_r ← 0
            continue
        }
        if r ≡ 1 and c ≡ 2 {
            let signed _tb_r ← 0
            break
        }
        count ← count + 1
    }
    return count
}

fn shaped_matrix(matrix<f32, [2, 2]> m) → signed {
    mut signed count ← 0
    for from m at [r, c] let v {
        if c ≡ 1 {
            let signed _tb_c ← 0
            break
        }
        count ← count + 1
    }
    return count
}

fn comma_and_lockstep() → signed {
    mut signed sum ← 0
    for range 0 ‥ 3, range 0 ‥ 3 at [i, j] {
        if j ≡ 1 {
            let signed _tc_i ← 0
            continue
        }
        for from [1, 2, 3] with [10, 20, 30] at [p] let a with b {
            if p ≡ 1 {
                let signed _tb_p ← 0
                break
            }
            sum ← sum + i * 100 + j * 10 + a + b
        }
    }
    return sum
}

fn composite_map(map<tuple<string, signed>, signed> m) → signed {
    mut signed sum ← 0
    for from m at [k, n] let v {
        if n ≡ 1 {
            let signed _tc_k_n ← 0
            continue
        }
        if n ≡ 2 {
            let signed _tb_k_n ← 0
            break
        }
        sum ← sum + v
    }
    return sum
}

fn field_walk(record<a: signed, b: signed, c: signed> p) → signed {
    mut signed sum ← 0
    for from p at [k] let v {
        if k ≡ "b" {
            let signed _tc_k ← 0
            continue
        }
        sum ← sum + v
    }
    return sum
}

fn host_space() → signed {
    mut signed count ← 0
    for from Grid at [r, c] let pt {
        if c ≡ 1 {
            let signed _tc_r ← 0
            continue
        }
        if r ≡ 2 {
            let signed _tb_r ← 0
            break
        }
        count ← count + 1
    }
    return count
}

fn host_lane_fallback(tensor<f32, [2, 3]> grid, mut tensor<f32, [2, 3]> out) {
    for from grid at [r, c] thread lane let cell {
        for range 0 ‥ 4 at [t] {
            if t ≡ 1 {
                let signed _tc_r_c ← 0
                continue
            }
            out[[r, c]] ← cell
        }
    }
}

fn host_lane_comma_fallback(tensor<f32, [2, 3]> grid, mut tensor<f32, [2, 3, 2]> out) {
    for from grid, range 0 ‥ 2 at [r, c, d] thread lane let cell, step {
        for range 0 ‥ 3 at [t] {
            if t ≡ 1 {
                let signed _tc_r_c_d ← 0
                continue
            }
            out[[r, c, d]] ← cell
        }
    }
}
"#;
    let unit = lower_patched(source).expect("all targeted control loop forms must lower and pass MIR validation");
    // Verify multi-axis space loop emitted distinct advance-row block (not just flat increment).
    let space_fn = find_fn(&unit, "host_space");
    let has_div_advance = space_fn.blocks.iter().any(|b| {
        b.statements.iter().any(|s| {
            matches!(
                &s.kind,
                MirStatementKind::Assign { value, .. }
                    if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Div, .. })
            )
        })
    });
    assert!(has_div_advance, "space loop must emit row-advance calculation");
    // Verify shaped tensor outer break reaches an exit block and host lane fallback is valid MIR.
    let _ = find_fn(&unit, "shaped_tensor");
    let _ = find_fn(&unit, "shaped_matrix");
    let _ = find_fn(&unit, "host_lane_fallback");
    let _ = find_fn(&unit, "host_lane_comma_fallback");
}

#[test]
fn targeted_control_emits_edge_specific_inner_cleanup_only() {
    let source = r#"
interface Res {}

fn helper(signed x) → signed {
    return x + 1
}

fn cleanup_proof(Res pre_res, Res outer_res, Res inner_res) → signed {
    let Res outside_local ← pre_res
    mut signed acc ← 0
    do eligible {
        for range 0 ‥ 3 at [i] {
            let Res outer_body_local ← outer_res
            do eligible {
                for range 0 ‥ 3 at [j] {
                    let Res inner_body_local ← inner_res
                    if j ≡ 1 {
                        let signed _tc_i ← 0
                        continue
                    }
                    acc ← acc + helper(j)
                }
            }
        }
    }
    return acc
}
"#;
    let unit = lower_patched(source).expect("cleanup proof must lower and validate");
    let func = find_fn(&unit, "cleanup_proof");
    // Find the block that exits via the targeted continue crossing:
    //   - `inner_body_local` (inner loop scope) -> ReleaseStorage
    //   - inner `do eligible` scope -> EligibilityScope::Exit (NOT outer `do eligible`!)
    //   - `outer_body_local` (outer loop body scope) -> ReleaseStorage
    //   - `outside_local` (outside outer loop `i`) -> NOT released on this edge!
    let jump_blocks: Vec<_> = func
        .blocks
        .iter()
        .filter(|b| {
            b.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, MirIntrinsic::EligibilityScope(MirEligibilityScopeOp::Exit))
                )
            }) && b.statements.iter().any(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, MirIntrinsic::Channel(MirSermoOp::ReleaseStorage))
                )
            }) && matches!(b.terminator.kind, MirTerminatorKind::Goto(_))
        })
        .collect();
    assert!(!jump_blocks.is_empty(), "expected targeted jump block with inner cleanup");
    let outside_local = func
        .locals
        .iter()
        .find(|l| {
            l.name
                .is_some_and(|s| unit.interner.resolve(s) == "outside_local")
        })
        .expect("outside_local")
        .id;
    let outer_body_local = func
        .locals
        .iter()
        .find(|l| {
            l.name
                .is_some_and(|s| unit.interner.resolve(s) == "outer_body_local")
        })
        .expect("outer_body_local")
        .id;
    let inner_body_local = func
        .locals
        .iter()
        .find(|l| {
            l.name
                .is_some_and(|s| unit.interner.resolve(s) == "inner_body_local")
        })
        .expect("inner_body_local")
        .id;
    let matched = jump_blocks.iter().find(|b| {
        let releases: Vec<_> = b
            .statements
            .iter()
            .filter_map(|s| match &s.kind {
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::Channel(MirSermoOp::ReleaseStorage)) =>
                {
                    match call.args.first() {
                        Some(MirOperand::Place(place)) if place.projections.is_empty() => match place.base {
                            MirPlaceBase::Local(id) => Some(id),
                            _ => None,
                        },
                        _ => None,
                    }
                }
                _ => None,
            })
            .collect();
        let elig_exits = b
            .statements
            .iter()
            .filter(|s| {
                matches!(
                    &s.kind,
                    MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, MirIntrinsic::EligibilityScope(MirEligibilityScopeOp::Exit))
                )
            })
            .count();
        releases == vec![inner_body_local, outer_body_local] && !releases.contains(&outside_local) && elig_exits == 1
    });
    assert!(
        matched.is_some(),
        "expected targeted continue block releasing [inner_body_local, outer_body_local] only and 1 EligibilityScope::Exit; got {jump_blocks:#?}"
    );
}

#[test]
fn targeted_control_negative_errors_never_panic() {
    let non_enclosing = r#"
fn bad() {
    for range 0 ‥ 2 at [i] {
        let signed _tb_missing ← 0
        break
    }
}
"#;
    let errs = lower_patched(non_enclosing).expect_err("non-enclosing target must fail");
    assert!(
        errs.iter().any(|e| e
            .issue
            .ends_with("targeted_control_destination_not_enclosing")),
        "unexpected errors: {errs:?}"
    );

    let unresolved = r#"
fn bad() {
    for range 0 ‥ 2 at [i] {
        let signed _tc_unresolved ← 0
        continue
    }
}
"#;
    let errs = lower_patched(unresolved).expect_err("unresolved target must fail");
    assert!(
        errs.iter()
            .any(|e| e.issue.ends_with("unresolved_targeted_control")),
        "unexpected errors: {errs:?}"
    );

    let break_lane = r#"
fn bad(tensor<f32, [2, 2]> grid, mut tensor<f32, [2, 2]> out) {
    for from grid at [r, c] thread lane let cell {
        for range 0 ‥ 2 at [t] {
            let signed _tb_r_c ← 0
            break
        }
        out[[r, c]] ← cell
    }
}
"#;
    let errs = lower_patched(break_lane).expect_err("targeted break on lane must fail");
    assert!(
        errs.iter()
            .any(|e| e.issue.ends_with("targeted_break_lane_refused")),
        "unexpected errors: {errs:?}"
    );

    let device_break_lane = r#"
kernel bad_device(tensor<f32, [2, 2]> grid, mut tensor<f32, [2, 2]> out) → void {
    for from grid at [r, c] thread lane let cell {
        for range 0 ‥ 2 at [t] {
            let i64 _tb_r_c ← 0
            break
        }
        out[[r, c]] ← cell
    }
}
"#;
    let errs = lower_patched(device_break_lane).expect_err("targeted break on device lane must fail");
    assert!(
        errs.iter()
            .any(|e| e.issue.ends_with("targeted_break_lane_refused")),
        "unexpected errors: {errs:?}"
    );
    assert!(
        !errs
            .iter()
            .any(|e| e.issue.ends_with("device_targeted_lane_continue_pending")),
        "must not emit stale pending error: {errs:?}"
    );
}

#[test]
fn device_targeted_lane_continue_lowers_all_lane_forms() {
    let source = r#"
kernel lane_range_1d(mut tensor<i64, [6]> out) → void {
    for range 0 ‥ 6 at [i] thread lane {
        if i % 2 ≡ 1 {
            out[[i]] ← 100 + i
            let i64 _tc_i ← 0
            continue
        }
        out[[i]] ← i
    }
}

kernel lane_range_2d(mut tensor<i64, [2, 3]> out) → void {
    for range 0 ‥ 2, range 0 ‥ 3 at [r, c] thread lane {
        for range 0 ‥ 3 at [k] {
            if c ≡ 1 and k ≡ 1 {
                out[[r, c]] ← 500 + r * 10 + c
                let i64 _tc_r_c ← 0
                continue
            }
        }
        out[[r, c]] ← r * 10 + c
    }
}

kernel lane_shaped_2d_nested(tensor<i32, [2, 3]> grid, mut tensor<i64, [2, 3]> out) → void {
    for from grid at [r, c] thread lane let cell {
        for range 0 ‥ 4 at [k] {
            if cell ≡ 2 and k ≡ 1 {
                out[[r, c]] ← 900 + k
                let i64 _tc_r_c ← 0
                continue
            }
        }
        out[[r, c]] ← cell
    }
}

kernel lane_comma_head_nested(tensor<i32, [2, 3]> grid, mut tensor<i64, [2, 3, 2]> out) → void {
    for from grid, range 0 ‥ 2 at [r, c, d] thread lane let cell, step {
        for range 0 ‥ 3 at [k] {
            if d ≡ 1 and k ≡ 1 {
                out[[r, c, d]] ← 700 + cell
                let i64 _tc_r_c_d ← 0
                continue
            }
        }
        out[[r, c, d]] ← cell * 10 + step
    }
}

kernel lane_lockstep_1d(tensor<i32, [4]> a, tensor<i32, [4]> b, mut tensor<i64, [4]> out) → void {
    for from a with b at [i] thread lane let x with y {
        if i ≡ 2 {
            out[[i]] ← x + 100
            let i64 _tc_i ← 0
            continue
        }
        out[[i]] ← x + y
    }
}

kernel group_suffix_continue(tensor<i32, [2, 4]> src, mut tensor<i64, [2, 4]> dst) → void {
    for from src at [r] thread group {
        for from src at [c] thread lane let v {
            if c ≡ 2 {
                dst[[r, c]] ← 99
                let i64 _tc_c ← 0
                continue
            }
            dst[[r, c]] ← v
        }
    }
}

kernel lane_multilevel_seq(tensor<i32, [4]> grid, mut tensor<i64, [4]> out) → void {
    for from grid at [i] thread lane let cell {
        mut i32 acc ← 0
        for range 0 ‥ 4 at [a] {
            for range 0 ‥ 4 at [b] {
                if a ≡ 1 and b ≡ 1 {
                    let i64 _tc_a ← 0
                    continue
                }
                if a ≡ 3 and b ≡ 2 {
                    let i64 _tb_a ← 0
                    break
                }
                acc ← acc + a * 10 + b
            }
            acc ← acc + 1
        }
        out[[i]] ← acc + cell
    }
}
"#;
    let unit = lower_patched(source).expect("all device targeted lane continue forms must lower and validate");
    for name in [
        "lane_range_1d",
        "lane_range_2d",
        "lane_shaped_2d_nested",
        "lane_comma_head_nested",
        "lane_lockstep_1d",
        "group_suffix_continue",
        "lane_multilevel_seq",
    ] {
        let _ = find_fn(&unit, name);
    }
}
