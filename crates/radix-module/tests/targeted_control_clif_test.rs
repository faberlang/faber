#![cfg(feature = "mir-clif")]

//! End-to-end CPU CLIF-JIT execution proofs for targeted `break at [...]` and
//! `continue at [...]` (`#175`, `#19`) across sequential loops, shaped tensors
//! and matrices, comma multi-clause & lockstep loops, composite-key maps, record
//! field walks, host space loops, unrolled bounded lists, host `thread lane`
//! fallback, and inner `do eligible` / heap resource cleanup.

use handroll::FxHashMap;
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
use radix_hir::{
    ControlDestinations, DefId, HirBlock, HirControlTarget, HirExpression, HirExpressionKind, HirId, HirStatementKind,
    LibraryRegistry, TargetDescriptor,
};
use radix_lexer::{Interner, Symbol};
use radix_module::Target;
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::LocalePack;
use radix_semantic::{FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, SemanticResult};

const SOURCE: &str = r#"
space SpaceGrid {
    axis size row ∈ 0 ‥ 3
    axis size col ∈ 0 ‥ 3
}

fn nested_seq_2d() → signed {
    mut signed sum ← 0
    for range 0 ‥ 4 at [i] {
        for range 0 ‥ 4 at [j] {
            if i ≡ 1 and j ≡ 2 {
                let signed _tc_i ← 0
                continue
            }
            if i ≡ 3 and j ≡ 1 {
                let signed _tb_i ← 0
                break
            }
            sum ← sum + i * 10 + j
        }
        sum ← sum + 100
    }
    return sum
}

fn nested_seq_3d() → signed {
    mut signed sum ← 0
    for range 0 ‥ 3 at [i] {
        for range 0 ‥ 3 at [j] {
            for range 0 ‥ 3 at [k] {
                if i ≡ 0 and j ≡ 1 and k ≡ 1 {
                    let signed _tc_j ← 0
                    continue
                }
                if i ≡ 1 and j ≡ 1 and k ≡ 0 {
                    let signed _tb_j ← 0
                    break
                }
                if i ≡ 2 and j ≡ 0 and k ≡ 1 {
                    let signed _tb_i ← 0
                    break
                }
                sum ← sum + 1
            }
        }
    }
    return sum
}

fn shaped_tensor_targeted() → signed {
    let tensor<f32, [3, 4]> t ← [
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0,
        9.0, 10.0, 11.0, 12.0
    ] ↦ tensor<f32, [3, 4]>
    mut signed sum ← 0
    for from t at [r, c] let v {
        if r ≡ 0 and c ≡ 2 {
            let signed _tc_r ← 0
            continue
        }
        if r ≡ 1 and c ≡ 1 {
            let signed _tb_c ← 0
            break
        }
        if r ≡ 2 and c ≡ 2 {
            let signed _tb_r ← 0
            break
        }
        sum ← sum + r * 10 + c
    }
    return sum
}

fn shaped_matrix_targeted() → signed {
    let matrix<f32, [2, 3]> m ← empty
    mut signed sum ← 0
    for from m at [r, c] let v {
        if r ≡ 0 and c ≡ 1 {
            let signed _tc_r ← 0
            continue
        }
        if r ≡ 1 and c ≡ 2 {
            let signed _tb_r ← 0
            break
        }
        sum ← sum + r * 10 + c
    }
    return sum
}

fn comma_and_lockstep_targeted() → signed {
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
            sum ← sum + i * 100 + a + b
        }
    }
    return sum
}

fn bounded_list_targeted() → signed {
    let list<signed, size 4> xs ← [10, 20, 30, 40]
    mut signed sum ← 0
    for from xs at [i] let x {
        if i ≡ 1 {
            let signed _tc_i ← 0
            continue
        }
        if i ≡ 3 {
            let signed _tb_i ← 0
            break
        }
        sum ← sum + x
    }
    return sum
}

fn composite_map_targeted() → signed {
    mut map<tuple<string, signed>, signed> m ← empty
    m[["a", 1]] ← 10
    m[["b", 2]] ← 20
    m[["c", 3]] ← 30
    mut signed kept ← 0
    for from m at [k, n] let v {
        if n ≡ 2 {
            let signed _tc_k_n ← 0
            continue
        }
        kept ← kept + v
    }
    mut signed stopped ← 0
    for from m at [k, n] let v {
        if stopped ≽ 10 {
            let signed _tb_k_n ← 0
            break
        }
        stopped ← stopped + v
    }
    mut signed flag ← 0
    if stopped ≻ 0 {
        flag ← 1
    }
    return kept * 100 + flag
}

fn field_walk_targeted() → signed {
    let record<a: signed, b: signed, c: signed> p ← record<a: signed, b: signed, c: signed> { a = 1, b = 10, c = 100 }
    mut signed sum ← 0
    for from p at [k] let v {
        if k ≡ "b" {
            let signed _tc_k ← 0
            continue
        }
        sum ← sum + v
    }
    mut signed first_only ← 0
    for from p at [k] let v {
        first_only ← first_only + v
        let signed _tb_k ← 0
        break
    }
    return sum * 10 + first_only
}

fn space_loop_targeted() → signed {
    mut signed sum ← 0
    for from SpaceGrid at [r, c] let pt {
        if r ≡ 0 and c ≡ 1 {
            let signed _tc_r ← 0
            continue
        }
        if r ≡ 1 and c ≡ 1 {
            let signed _tb_c ← 0
            break
        }
        if r ≡ 2 and c ≡ 2 {
            let signed _tb_r ← 0
            break
        }
        sum ← sum + r * 10 + c
    }
    return sum
}

fn run_host_lane(tensor<f32, [2, 3]> grid, mut tensor<f32, [2, 3]> out) {
    for from grid at [r, c] thread lane let cell {
        for range 0 ‥ 3 at [k] {
            if k ≡ 1 {
                let signed _tc_r_c ← 0
                continue
            }
            out[[r, c]] ← cell
        }
    }
}

fn host_lane_continue_nested() → signed {
    let tensor<f32, [2, 3]> grid ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] ↦ tensor<f32, [2, 3]>
    mut tensor<f32, [2, 3]> out ← [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] ↦ tensor<f32, [2, 3]>
    run_host_lane(grid, mut out)
    mut signed total ← 0
    for from out at [r, c] let v {
        if v ≻ 0.0 {
            total ← total + 1
        }
    }
    return total
}

fn cleanup_across_eligible() → signed {
    mut signed sum ← 0
    for range 0 ‥ 3 at [i] {
        do eligible {
            for range 0 ‥ 3 at [j] {
                let list<signed> tmp ← [i, j]
                if j ≡ 1 {
                    let signed _tc_i ← 0
                    continue
                }
                sum ← sum + tmp[0] * 10 + tmp[1]
            }
        }
        sum ← sum + 100
    }
    return sum
}

main {
    assert nested_seq_2d() ≡ 343
    assert nested_seq_3d() ≡ 11
    assert shaped_tensor_targeted() ≡ 52
    assert shaped_matrix_targeted() ≡ 21
    assert comma_and_lockstep_targeted() ≡ 333
    assert bounded_list_targeted() ≡ 40
    assert composite_map_targeted() ≡ 4001
    assert field_walk_targeted() ≡ 1011
    assert space_loop_targeted() ≡ 51
    assert host_lane_continue_nested() ≡ 6
    assert cleanup_across_eligible() ≡ 30
}
"#;

struct Patcher<'a> {
    interner: &'a Interner,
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
            .unwrap_or_else(|| panic!("no enclosing destination matching `{name}`"));
        let coordinates = desc
            .coordinates
            .iter()
            .map(|id| (*id, self.def_names[id]))
            .collect();
        Some((is_break, HirControlTarget { coordinates, target_id: Some(desc.target_id) }))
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

fn patch_targeted_jumps(analysis: &mut SemanticResult, interner: &Interner) {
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
    struct NameCollector<'a> {
        interner: &'a Interner,
        def_names: &'a mut FxHashMap<DefId, Symbol>,
    }
    impl HirVisitor for NameCollector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            match &expr.kind {
                HirExpressionKind::For { coordinates, .. } | HirExpressionKind::ForLockstep { coordinates, .. } => {
                    for &(def, sym) in coordinates {
                        self.def_names.insert(def, sym);
                    }
                }
                HirExpressionKind::ForFields { name_binding, .. } => {
                    if let Some(sym) = self.interner.lookup("k") {
                        self.def_names.insert(*name_binding, sym);
                    }
                }
                _ => {}
            }
            walk_expr(self, expr);
        }
    }
    let mut collector = NameCollector { interner, def_names: &mut def_names };
    collector.visit_program(hir);

    let mut patcher = Patcher { interner, destinations, def_names, active: Vec::new(), pending: None };
    patcher.visit_program_mut(hir);
    assert!(patcher.pending.is_none(), "unconsumed marker");
}

#[test]
fn targeted_control_executes_clif_jit() {
    const CHILD: &str = "RADIX_TARGETED_CONTROL_CLIF_CHILD";
    if std::env::var_os(CHILD).is_some() {
        faber_cli::package::register_clif_runtime();
        let pack =
            LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path("en")).expect("en locale pack");
        let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(SOURCE, &pack));
        assert!(parsed.errors.is_empty(), "parse failed: {:?}", parsed.errors);
        let program = parsed.program.as_ref().expect("parsed program");
        let mut config = PassConfig::for_target(Target::MirClif);
        config.locale_pack = Some(pack.clone());
        let mut analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
        assert!(analysis.success(), "semantic failed: {:?}", analysis.diagnostics);
        patch_targeted_jumps(&mut analysis, &parsed.interner);

        let libraries = LibraryRegistry::default();
        let function_facts = FunctionFactTable::default();
        let resolved_uses = ResolvedUseIndex::default();
        let qualified_identities = QualifiedIdentityTable::default();
        let provenance = FunctionProvenanceTable::default();
        let display_tokens = DisplayTokens::latin();
        let hir = analysis.hir.as_ref().expect("HIR");
        let view = AnalyzedModuleApplicationView {
            stamp: AnalysisStamp::from_persisted(1),
            hir,
            types: &analysis.types,
            shape_obligations: &analysis.shape_obligations,
            kernel_requirements: &analysis.kernel_requirements,
            kernel_eligibility: &analysis.kernel_eligibility,
            tensor_edge_policies: &analysis.tensor_edge_policies,
            resolver: &analysis.resolver,
            annotation_contracts: &analysis.annotation_contracts,
            libraries: &libraries,
            function_facts: &function_facts,
            resolved_uses: &resolved_uses,
            qualified_identities: &qualified_identities,
            package_import_identities: None,
            provenance: &provenance,
            radix_lanes: &analysis.radix_lanes,
            gpu_builtins: &analysis.gpu_builtins,
            cli_program: None,
            display_tokens: &display_tokens,
            interner: &parsed.interner,
        };
        let lowered =
            radix_mir_lower::lower::lower_analyzed_unit(view, radix_mir_lower::lower::MirLoweringOptions::default())
                .expect("MIR lowering failed");
        let runtime = radix_module::installed_clif_runtime().expect("installed CLIF runtime");
        let route = radix_mir_clif::capability::DeviceRoute::default();
        let program =
            radix_mir_clif::emit_jit_with_device(&lowered.validated, &lowered.interner, &runtime.symbols(), &route)
                .expect("CLIF JIT compile failed");
        faber_cli::package::run_image_or_refuse(|| Ok(program));
    }

    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "targeted_control_clif_test::targeted_control_executes_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&child.stdout);
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "child failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
}
