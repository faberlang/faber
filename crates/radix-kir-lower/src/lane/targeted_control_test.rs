//! End-to-end verification of targeted `continue at [...]` on device `thread lane`
//! kernels and multi-level sequential `break at [...]` / `continue at [...]` inside
//! `thread lane` kernels (`#176`, `#19`).
//!
//! Every case runs through:
//! 1. parse + semantic analysis (`radix_parser`, `radix_semantic`)
//! 2. HIR targeted-control patching (matching `radix-mir-lower`'s `#175` helper)
//! 3. device MIR lowering & validation (`radix_mir_lower`)
//! 4. device program planning (`build_device_program_with_emissions`)
//! 5. KIR lowering & validation for BOTH `Target::metal()` AND `Target::cranelift()`
//! 6. bit-exact execution on BOTH `radix_kir_oracle` AND `radix_kir_clif`
//! 7. exact equality against the independent host reference computation.
//!
//! Also verifies:
//! - standalone lane kernels insert zero `Stmt::Barrier` statements
//! - `strict_prefix_group` suffix `continue at [c]` keeps the post-pass `Stmt::Barrier`
//!   and processes later strided cells on both Metal and Cranelift
//! - multi-level nested `continue at [c]` targeting a `strict_prefix_group` suffix pass
//!   is refused rather than emitting `Stmt::Return` past the workgroup barrier.

use crate::device_program::{
    DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
    launch_geometry::geometry_for_call,
};
use crate::profile::lower_kernel;
use radix_hir::visit::{HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut};
use radix_hir::{
    ControlDestinations, HirBlock, HirControlTarget, HirExpression, HirExpressionKind, HirId,
    HirStatementKind, LibraryRegistry, TargetDescriptor,
};
use radix_kir::ir::StorePolicy;
use radix_kir::{Determinism, Param, ScalarType, Stmt, Target};
use radix_kir_oracle::{Buffer as OracleBuffer, Memory, Value};
use radix_lexer::{Interner, Symbol};
use radix_mir_lower::lower::{KernelLowering, MirLoweringOptions, lower_analyzed_unit};
use radix_runtime_contract::display_tokens::DisplayTokens;
use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
use radix_semantic::capability::FunctionProvenanceTable;
use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
use radix_semantic::{
    FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, SemanticResult,
};
use std::collections::HashMap;

struct Patcher<'a> {
    interner: &'a Interner,
    destinations: HashMap<HirId, Vec<TargetDescriptor>>,
    def_names: HashMap<radix_hir::DefId, Symbol>,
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
        Some((
            is_break,
            HirControlTarget {
                coordinates,
                target_id: Some(desc.target_id),
            },
        ))
    }

    fn collect_names_expr(&mut self, expr: &HirExpression) {
        match &expr.kind {
            HirExpressionKind::For { coordinates, .. }
            | HirExpressionKind::ForLockstep { coordinates, .. } => {
                for &(def, sym) in coordinates {
                    self.def_names.insert(def, sym);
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

fn patch_targeted_jumps(analysis: &mut SemanticResult, interner: &Interner) {
    let destinations: HashMap<HirId, Vec<TargetDescriptor>> = analysis
        .presentation
        .loops
        .control_destinations
        .iter()
        .filter_map(|(id, dest)| match dest {
            ControlDestinations::Targetable(list) => Some((*id, list.clone())),
            ControlDestinations::NonTargetable => None,
        })
        .collect();
    let mut def_names = HashMap::new();
    for witness in &analysis.presentation.loops.range_coordinates {
        def_names.insert(witness.local, witness.name);
    }
    let hir = analysis.hir.as_mut().expect("HIR");
    struct Namer<'a> {
        destinations: &'a HashMap<HirId, Vec<TargetDescriptor>>,
        def_names: &'a mut HashMap<radix_hir::DefId, Symbol>,
    }
    impl HirVisitor for Namer<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.destinations.contains_key(&expr.id)
                && let HirExpressionKind::For { coordinates, .. }
                | HirExpressionKind::ForLockstep { coordinates, .. } = &expr.kind
            {
                for &(def, sym) in coordinates {
                    self.def_names.insert(def, sym);
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut namer = Namer {
        destinations: &destinations,
        def_names: &mut def_names,
    };
    namer.visit_program(hir);

    let mut patcher = Patcher {
        interner,
        destinations,
        def_names,
        active: Vec::new(),
        pending: None,
    };
    patcher.visit_program_mut(hir);
    assert!(
        patcher.pending.is_none(),
        "unconsumed targeted control marker left after patching"
    );
}

fn analyze_and_patch(source: &str) -> (SemanticResult, Interner) {
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(
        parsed.errors.is_empty(),
        "parse failed: {:?}",
        parsed.errors
    );
    let mut config = PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    let mut analysis = radix_semantic::analyze(
        parsed.program.as_ref().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(
        analysis.success(),
        "semantic analysis failed: {:?}",
        analysis.diagnostics
    );
    patch_targeted_jumps(&mut analysis, &parsed.interner);
    (analysis, parsed.interner)
}

fn has_barrier(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Barrier => true,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => has_barrier(then_block) || has_barrier(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => has_barrier(body),
        _ => false,
    })
}

fn make_i32_buf(vals: &[i32]) -> OracleBuffer {
    let mut buf = OracleBuffer::zeroed(ScalarType::I32, vals.len());
    for (idx, v) in vals.iter().enumerate() {
        buf.write(idx as i128, &Value::Int(i128::from(*v)), StorePolicy::Plain)
            .expect("write");
    }
    buf
}

fn make_i64_buf(vals: &[i64]) -> OracleBuffer {
    let mut buf = OracleBuffer::zeroed(ScalarType::I64, vals.len());
    for (idx, v) in vals.iter().enumerate() {
        buf.write(idx as i128, &Value::Int(i128::from(*v)), StorePolicy::Plain)
            .expect("write");
    }
    buf
}

enum BufInit {
    I32(Vec<i32>, Vec<u64>),
    I64(Vec<i64>, Vec<u64>),
}

impl BufInit {
    fn shape(&self) -> &[u64] {
        match self {
            Self::I32(_, s) | Self::I64(_, s) => s,
        }
    }

    fn oracle_buf(&self) -> OracleBuffer {
        match self {
            Self::I32(v, _) => make_i32_buf(v),
            Self::I64(v, _) => make_i64_buf(v),
        }
    }
}

/// Lower `source` in BOTH host mode (asserting valid host MIR) and device mode,
/// then lower the single kernel to KIR for both `Target::metal()` and `Target::cranelift()`,
/// validate both, run both on `radix_kir_oracle::run_legalized`, and run the Cranelift
/// program natively via `radix_kir_clif::kir::compile_lane_stage`.
/// Returns the output buffer cells (last buffer parameter) after asserting exact bit-identity
/// across Metal oracle, Cranelift oracle, and Cranelift native JIT.
fn run_kernel_all_backends(source: &str, bufs: &[BufInit], expect_barrier: bool) -> Vec<i64> {
    let (analysis, interner) = analyze_and_patch(source);
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("HIR"),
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
        interner: &interner,
    };

    // Host lowering must also accept and validate the identical patched HIR.
    let _host = lower_analyzed_unit(
        view,
        MirLoweringOptions {
            kernel_lowering: KernelLowering::Host,
            ..MirLoweringOptions::default()
        },
    )
    .expect("host MIR lowering must succeed");

    let lowered =
        lower_analyzed_unit(view, MirLoweringOptions::default()).expect("device MIR lowering");
    let (device, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    assert_eq!(device.kernels.len(), 1, "expected exactly one kernel");

    let shapes: Vec<Vec<u64>> = bufs.iter().map(|b| b.shape().to_vec()).collect();
    let _geom = geometry_for_call(&device.kernels[0], &shapes).expect("call geometry");

    let mut oracle_results: Vec<Vec<i64>> = Vec::new();
    let mut clif_program = None;
    let mut out_len = 0;

    for target in [Target::metal(), Target::cranelift()] {
        let programs = lower_kernel(
            &lowered.validated,
            &lowered.device_function_metadata,
            &device.kernels[0],
            &emissions[0],
            &target,
            Determinism::Bounded,
        )
        .unwrap_or_else(|e| panic!("{}: lower_kernel failed: {e:?}", target.id));
        assert_eq!(programs.len(), 1, "{}: expected one stage class", target.id);
        let program = &programs[0];
        radix_kir::validate(program, &target)
            .unwrap_or_else(|e| panic!("{}: KIR validate failed: {e:?}", target.id));

        let kernel_stage = program
            .stages
            .iter()
            .find_map(|s| s.kernel())
            .expect("kernel stage");
        if !expect_barrier {
            assert!(
                !has_barrier(&kernel_stage.body),
                "{}: standalone lane kernel must not emit Stmt::Barrier: {:?}",
                target.id,
                kernel_stage.body
            );
        }

        let buf_names: Vec<String> = kernel_stage
            .params
            .iter()
            .filter_map(|p| match p {
                Param::Buffer { name, .. } => Some(name.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            buf_names.len(),
            bufs.len(),
            "{}: buffer parameter count mismatch: {buf_names:?}",
            target.id
        );

        let mut memory = Memory::new();
        for (name, init) in buf_names.iter().zip(bufs) {
            memory = memory.with_buffer(name, init.oracle_buf());
            for (axis, extent) in init.shape().iter().enumerate() {
                memory = memory.with_extent(name, axis as u8, *extent);
            }
        }
        let run = radix_kir_oracle::run_legalized(program, &target, &mut memory)
            .unwrap_or_else(|e| panic!("{}: oracle failed: {e:?}", target.id));
        assert_eq!(run.fault, None, "{}: oracle faulted", target.id);

        let out_name = buf_names.last().unwrap();
        let len: usize = bufs.last().unwrap().shape().iter().product::<u64>() as usize;
        out_len = len;
        let out_vals: Vec<i64> = (0..len)
            .map(
                |idx| match memory.buffer(out_name).unwrap().read(idx as i128).unwrap() {
                    Value::Int(v) => v as i64,
                    other => panic!("{}: unexpected cell {other:?}", target.id),
                },
            )
            .collect();
        oracle_results.push(out_vals);
        if target.id == Target::cranelift().id {
            clif_program = Some(program.clone());
        }
    }

    assert_eq!(
        oracle_results[0], oracle_results[1],
        "Metal oracle and Cranelift oracle must match bit-identically"
    );

    // Execute Cranelift program natively via radix_kir_clif::kir::compile_lane_stage.
    let clif_target = Target::cranelift();
    let clif_prog = clif_program.expect("clif program");
    let stage = radix_kir_clif::kir::compile_lane_stage(&clif_prog, &clif_target, 0)
        .expect("radix_kir_clif compiles lane stage");
    let total_lanes: u64 = bufs.last().unwrap().shape().iter().product();
    let mut backing_i32: Vec<Vec<i32>> = Vec::new();
    let mut backing_i64: Vec<Vec<i64>> = Vec::new();
    enum Backing {
        I32(usize),
        I64(usize),
    }
    let mut slots = Vec::new();
    for init in bufs {
        match init {
            BufInit::I32(v, _) => {
                let idx = backing_i32.len();
                backing_i32.push(v.clone());
                slots.push(Backing::I32(idx));
            }
            BufInit::I64(v, _) => {
                let idx = backing_i64.len();
                backing_i64.push(v.clone());
                slots.push(Backing::I64(idx));
            }
        }
    }
    let rows: Vec<radix_kir_clif::PackedArgRepr> = slots
        .iter()
        .map(|slot| match *slot {
            Backing::I32(idx) => {
                let len = std::mem::size_of_val(backing_i32[idx].as_slice());
                let ptr = backing_i32[idx].as_mut_ptr();
                radix_kir_clif::PackedArgRepr {
                    read: ptr.cast(),
                    scratch: ptr.cast(),
                    len,
                    element: std::mem::size_of::<i32>() as u32,
                }
            }
            Backing::I64(idx) => {
                let len = std::mem::size_of_val(backing_i64[idx].as_slice());
                let ptr = backing_i64[idx].as_mut_ptr();
                radix_kir_clif::PackedArgRepr {
                    read: ptr.cast(),
                    scratch: ptr.cast(),
                    len,
                    element: std::mem::size_of::<i64>() as u32,
                }
            }
        })
        .collect();
    let mut status = [u32::MAX; 4];
    // SAFETY: all buffers in backing_i32/backing_i64 and status stay live and disjoint.
    unsafe {
        (stage.entry())(
            0,
            total_lanes,
            rows.as_ptr(),
            rows.len(),
            status.as_mut_ptr(),
        )
    };
    assert_eq!(
        status[radix_kir_clif::abi::STATUS_KIND],
        radix_kir_clif::abi::STATUS_OK,
        "radix_kir_clif status={status:?}"
    );
    let clif_vals = match slots.last().unwrap() {
        Backing::I64(idx) => backing_i64[*idx].clone(),
        Backing::I32(idx) => backing_i32[*idx].iter().map(|&v| i64::from(v)).collect(),
    };
    assert_eq!(clif_vals.len(), out_len);
    assert_eq!(
        clif_vals, oracle_results[0],
        "radix_kir_clif native output must match oracle bit-identically"
    );
    oracle_results.pop().unwrap()
}

#[test]
fn top_level_targeted_continue_1d_and_2d_shaped_and_lockstep_lane() {
    let shaped_1d = r#"
@ public
kernel lane_shaped_1d_top(tensor<i32, [6]> grid, mut tensor<i64, [6]> out) → void {
    for from grid at [i] thread lane let cell {
        if i % 2 ≡ 1 {
            out[[i]] ← 100 + cell
            let i64 _tc_i ← 0
            continue
        }
        out[[i]] ← cell
    }
}
"#;
    let actual = run_kernel_all_backends(
        shaped_1d,
        &[
            BufInit::I32(vec![1, 2, 3, 4, 5, 6], vec![6]),
            BufInit::I64(vec![0; 6], vec![6]),
        ],
        false,
    );
    assert_eq!(actual, vec![1, 102, 3, 104, 5, 106]);

    let shaped_2d = r#"
@ public
kernel lane_shaped_2d_top(tensor<i32, [2, 3]> grid, mut tensor<i64, [2, 3]> out) → void {
    for from grid at [r, c] thread lane let cell {
        if (r ≡ 0 and c ≡ 1) or (r ≡ 1 and c ≡ 0) {
            out[[r, c]] ← 900 + cell
            let i64 _tc_r_c ← 0
            continue
        }
        out[[r, c]] ← cell
    }
}
"#;
    let grid = vec![10, 20, 30, 40, 50, 60];
    let actual = run_kernel_all_backends(
        shaped_2d,
        &[
            BufInit::I32(grid, vec![2, 3]),
            BufInit::I64(vec![0; 6], vec![2, 3]),
        ],
        false,
    );
    assert_eq!(actual, vec![10, 920, 30, 940, 50, 60]);

    let lockstep_1d = r#"
@ public
kernel lane_lockstep_1d_top(tensor<i32, [4]> a, tensor<i32, [4]> b, mut tensor<i64, [4]> out) → void {
    for from a with b at [i] thread lane let x with y {
        if i ≡ 2 {
            out[[i]] ← 100 + x
            let i64 _tc_i ← 0
            continue
        }
        out[[i]] ← x + y
    }
}
"#;
    let actual_ls = run_kernel_all_backends(
        lockstep_1d,
        &[
            BufInit::I32(vec![1, 2, 3, 4], vec![4]),
            BufInit::I32(vec![10, 20, 30, 40], vec![4]),
            BufInit::I64(vec![0; 4], vec![4]),
        ],
        false,
    );
    assert_eq!(actual_ls, vec![11, 22, 103, 44]);
}

#[test]
fn nested_loop_targeted_continue_in_2d_lane_depth1_and_depth2() {
    let depth1 = r#"
@ public
kernel lane_shaped_2d_nested(tensor<i32, [2, 3]> grid, mut tensor<i64, [2, 3]> out) → void {
    for from grid at [r, c] thread lane let cell {
        mut i32 acc ← 0
        for range 0 ‥ 4 at [k] {
            if k ≡ cell % 4 and (r + c) % 2 ≡ 1 {
                out[[r, c]] ← 500 + r * 10 + c + acc
                let i64 _tc_r_c ← 0
                continue
            }
            acc ← acc + k + 1
        }
        out[[r, c]] ← acc
    }
}
"#;
    let grid = vec![1, 2, 3, 0, 1, 2];
    let expected: Vec<i64> = (0..2_i64)
        .flat_map(|r| {
            let grid = &grid;
            (0..3_i64).map(move |c| {
                let cell = i64::from(grid[(r * 3 + c) as usize]);
                let mut acc = 0_i64;
                for k in 0..4_i64 {
                    if k == cell % 4 && (r + c) % 2 == 1 {
                        return 500 + r * 10 + c + acc;
                    }
                    acc += k + 1;
                }
                acc
            })
        })
        .collect();
    let actual = run_kernel_all_backends(
        depth1,
        &[
            BufInit::I32(grid.clone(), vec![2, 3]),
            BufInit::I64(vec![0; 6], vec![2, 3]),
        ],
        false,
    );
    assert_eq!(actual, expected);

    let depth2 = r#"
@ public
kernel lane_shaped_2d_depth2(tensor<i32, [2, 3]> grid, mut tensor<i64, [2, 3]> out) → void {
    for from grid at [r, c] thread lane let cell {
        mut i32 acc ← 0
        for range 0 ‥ 3 at [k] {
            for range 0 ‥ 3 at [m] {
                if c ≡ 1 and k ≡ 1 and m ≡ 2 {
                    out[[r, c]] ← 700 + r * 10 + cell + acc
                    let i64 _tc_r_c ← 0
                    continue
                }
                acc ← acc + k * 3 + m + 1
            }
            acc ← acc + 100
        }
        out[[r, c]] ← acc + cell
    }
}
"#;
    let expected2: Vec<i64> = (0..2_i64)
        .flat_map(|r| {
            let grid = &grid;
            (0..3_i64).map(move |c| {
                let cell = i64::from(grid[(r * 3 + c) as usize]);
                let mut acc = 0_i64;
                for k in 0..3_i64 {
                    for m in 0..3_i64 {
                        if c == 1 && k == 1 && m == 2 {
                            return 700 + r * 10 + cell + acc;
                        }
                        acc += k * 3 + m + 1;
                    }
                    acc += 100;
                }
                acc + cell
            })
        })
        .collect();
    let actual2 = run_kernel_all_backends(
        depth2,
        &[
            BufInit::I32(grid, vec![2, 3]),
            BufInit::I64(vec![0; 6], vec![2, 3]),
        ],
        false,
    );
    assert_eq!(actual2, expected2);
}

#[test]
fn comma_head_and_range_2d_lane_targeted_continue() {
    let comma = r#"
@ public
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
"#;
    let grid = vec![1, 2, 3, 4, 5, 6];
    let mut expected = Vec::new();
    for r in 0..2 {
        for c in 0..3 {
            let cell = i64::from(grid[r * 3 + c]);
            for d in 0..2_i64 {
                if d == 1 {
                    expected.push(700 + cell);
                } else {
                    expected.push(cell * 10 + d);
                }
            }
        }
    }
    let actual = run_kernel_all_backends(
        comma,
        &[
            BufInit::I32(grid, vec![2, 3]),
            BufInit::I64(vec![0; 12], vec![2, 3, 2]),
        ],
        false,
    );
    assert_eq!(actual, expected);

    let lockstep_comma = r#"
@ public
kernel lane_lockstep_comma_nested(tensor<i32, [4]> a, tensor<i32, [4]> b, mut tensor<i64, [4, 2]> out) → void {
    for from a with b, exclusive 2 at [i, j] thread lane let x with y, d {
        for range 0 ‥ 3 at [k] {
            if j ≡ 1 and k ≡ 1 {
                out[[i, j]] ← 800 + x
                let i64 _tc_i_j ← 0
                continue
            }
        }
        out[[i, j]] ← x + y + d
    }
}
"#;
    let a = vec![1, 2, 3, 4];
    let b = vec![10, 20, 30, 40];
    let expected_lc: Vec<i64> = (0..4)
        .flat_map(|i| {
            let (xv, yv) = (i64::from(a[i]), i64::from(b[i]));
            [xv + yv, 800 + xv]
        })
        .collect();
    let actual_lc = run_kernel_all_backends(
        lockstep_comma,
        &[
            BufInit::I32(a, vec![4]),
            BufInit::I32(b, vec![4]),
            BufInit::I64(vec![0; 8], vec![4, 2]),
        ],
        false,
    );
    assert_eq!(actual_lc, expected_lc);
}

#[test]
fn multilevel_sequential_break_and_continue_inside_lane_kernel() {
    let source = r#"
@ public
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
                if b ≡ 0 and a ≡ 2 {
                    continue
                }
                acc ← acc + a * 10 + b
            }
            acc ← acc + 1
        }
        out[[i]] ← acc + cell
    }
}
"#;
    let grid = vec![5, 10, 15, 20];
    let expected: Vec<i64> = grid
        .iter()
        .map(|&cell| {
            let mut acc = 0_i64;
            'outer: for a in 0..4_i64 {
                for b in 0..4_i64 {
                    if a == 1 && b == 1 {
                        continue 'outer;
                    }
                    if a == 3 && b == 2 {
                        break 'outer;
                    }
                    if b == 0 && a == 2 {
                        continue;
                    }
                    acc += a * 10 + b;
                }
                acc += 1;
            }
            acc + i64::from(cell)
        })
        .collect();
    let actual = run_kernel_all_backends(
        source,
        &[
            BufInit::I32(grid, vec![4]),
            BufInit::I64(vec![0; 4], vec![4]),
        ],
        false,
    );
    assert_eq!(actual, expected);
}

#[test]
fn group_suffix_targeted_continue_preserves_barrier_and_refuses_multilevel_escape() {
    let width = crate::kernel_plan::GRID_REDUCE_WORKGROUP as usize;
    let cols = width + 4;
    let rows = 2;
    let source = format!(
        r#"
@ public
kernel group_suffix_tc(tensor<i32, [{rows}, {cols}]> src, mut tensor<i64, [{rows}, {cols}]> dst) → void {{
    for from src at [r] thread group {{
        for from src at [c] thread lane let v {{
            if c ≡ 2 or c ≡ {width} {{
                dst[[r, c]] ← 999
                let i64 _tc_c ← 0
                continue
            }}
            dst[[r, c]] ← v + r * 100
        }}
    }}
}}
"#
    );
    let src: Vec<i32> = (0..(rows * cols) as i32).collect();
    let mut expected = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            if c == 2 || c == width {
                expected.push(999);
            } else {
                expected.push(i64::from(src[r * cols + c]) + (r * 100) as i64);
            }
        }
    }
    let (analysis, interner) = analyze_and_patch(&source);
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("HIR"),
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
        interner: &interner,
    };
    let lowered =
        lower_analyzed_unit(view, MirLoweringOptions::default()).expect("device MIR lowering");
    let (device, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    for target in [Target::metal(), Target::cranelift()] {
        let programs = lower_kernel(
            &lowered.validated,
            &lowered.device_function_metadata,
            &device.kernels[0],
            &emissions[0],
            &target,
            Determinism::Bounded,
        )
        .unwrap_or_else(|e| panic!("{}: lower_kernel failed: {e:?}", target.id));
        let program = &programs[0];
        radix_kir::validate(program, &target).expect("KIR validates");
        let kernel = program
            .stages
            .iter()
            .find_map(|s| s.kernel())
            .expect("kernel stage");
        if target.id == Target::metal().id {
            assert!(
                has_barrier(&kernel.body),
                "Metal group suffix pass must retain its workgroup barrier"
            );
        }
        let mut memory = Memory::new()
            .with_buffer("b0", make_i32_buf(&src))
            .with_buffer("b1", make_i64_buf(&vec![0; rows * cols]))
            .with_extent("b0", 0, rows as u64)
            .with_extent("b0", 1, cols as u64)
            .with_extent("b1", 0, rows as u64)
            .with_extent("b1", 1, cols as u64);
        let run = radix_kir_oracle::run_legalized(program, &target, &mut memory).expect("oracle");
        assert_eq!(run.fault, None);
        let actual: Vec<i64> = (0..rows * cols)
            .map(
                |idx| match memory.buffer("b1").unwrap().read(idx as i128).unwrap() {
                    Value::Int(v) => v as i64,
                    other => panic!("unexpected {other:?}"),
                },
            )
            .collect();
        assert_eq!(actual, expected, "{}: group suffix output", target.id);
    }

    // Nested sequential loop doing targeted `continue at [c]` into a workgroup-strided
    // suffix pass MUST be refused rather than bypassing the post-pass barrier.
    let unsafe_nested = r#"
@ public
kernel group_suffix_nested_tc(tensor<i32, [2, 4]> src, mut tensor<i64, [2, 4]> dst) → void {
    for from src at [r] thread group {
        for from src at [c] thread lane let v {
            for range 0 ‥ 3 at [k] {
                if k ≡ 1 {
                    dst[[r, c]] ← 999
                    let i64 _tc_c ← 0
                    continue
                }
            }
            dst[[r, c]] ← v
        }
    }
}
"#;
    let (analysis, interner) = analyze_and_patch(unsafe_nested);
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir: analysis.hir.as_ref().expect("HIR"),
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
        interner: &interner,
    };
    let lowered =
        lower_analyzed_unit(view, MirLoweringOptions::default()).expect("device MIR lowering");
    let (device, _, emissions) = build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    let refusal = lower_kernel(
        &lowered.validated,
        &lowered.device_function_metadata,
        &device.kernels[0],
        &emissions[0],
        &Target::metal(),
        Determinism::Bounded,
    )
    .expect_err("multi-level escape targeting group suffix pass must be refused");
    let msg = format!("{refusal:?}");
    assert!(
        msg.contains("multi-level loop exit") || msg.contains("not a counted row pass"),
        "unexpected refusal: {refusal:?}"
    );
}
