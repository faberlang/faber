//! Unit tests for the ungrouped grid reduction's pure plan: the fold type and
//! block/slot layout, the fold order, and the destination policy.

use super::{
    ArgCoords, FLOAT_GRID_BLOCK, GRID_FOLD_PARTIALS, GridCombine, GridReduceSpec, OutIndex,
    fold_type, grid_layout, grid_order, landing,
};
use radix_kir::build::expr::lit_u32;
use radix_kir::fold::HalvingTree;
use radix_kir::ir::StorePolicy;
use radix_kir::ir::{Constant, Stmt};
use radix_kir::{
    Determinism, Expr, FoldOp, FoldOrder, KernelTier, ScalarType, Size, Target, VarId,
};

#[test]
fn few_wide_rows_keep_parallel_chunks_on_metal_only() {
    let metal = Target::metal();
    assert!(super::rows::prefer_chunks(&metal, 1, 65536));
    assert!(super::rows::prefer_chunks(&metal, 31, 4096));
    assert!(!super::rows::prefer_chunks(&metal, 32, 4096));
    assert!(!super::rows::prefer_chunks(&metal, 31, 4095));
    assert!(!super::rows::prefer_chunks(&Target::cranelift(), 1, 65536));
}

fn spec(op: FoldOp, elem: ScalarType) -> GridReduceSpec {
    GridReduceSpec {
        virtual_domain: None,
        ordered: false,
        name: "plan".into(),
        op,
        elem,
        value: crate::lane::ReduceValue::Number,
        term: None,
        group: None,
        group_captures: Vec::new(),
        group_empty: None,
        input: "x".into(),
        output: "out".into(),
        output_elem: ScalarType::F32,
        output_policy: StorePolicy::Plain,
        out_index: OutIndex::Const(0),
        arg_coords: ArgCoords::Flat,
        count: Size::Mul(
            Box::new(Size::extent("x", 0)),
            Box::new(Size::extent("x", 1)),
        ),
        determinism: Determinism::Bounded,
        combine: GridCombine::TwoStage,
    }
}

#[test]
fn a_cpu_float_sum_folds_canonical_blocks_left_to_right() {
    let layout = grid_layout(&spec(FoldOp::Sum, ScalarType::F32), &Target::cranelift())
        .expect("a float sum plans");
    assert!(layout.canonical_float);
    assert_eq!(layout.compute, ScalarType::F32);
    assert_eq!(layout.block, FLOAT_GRID_BLOCK);
    assert_eq!(layout.block_u32, FLOAT_GRID_BLOCK as u32);
    match grid_order(layout.canonical_float, None) {
        // One partial per block, no grid stage data: the block partials are
        // folded left to right by the next stage.
        FoldOrder::Defined {
            partials: 1,
            tree: HalvingTree,
            grid: None,
        } => {}
        other => panic!("canonical CPU float order: {other:?}"),
    }
}

#[test]
fn a_gpu_ordered_sum_keeps_the_256_partial_grid_order() {
    let target = Target::metal();
    let mut ordered = spec(FoldOp::Sum, ScalarType::F32);
    ordered.ordered = true;
    let layout = grid_layout(&ordered, &target).expect("an ordered GPU float sum plans");
    assert!(!layout.canonical_float);
    assert_eq!(layout.block, u64::from(GRID_FOLD_PARTIALS));
    assert_eq!(
        layout.slot_count,
        super::slots(&spec(FoldOp::Sum, ScalarType::F32).count, &target)
    );
    match grid_order(layout.canonical_float, None) {
        FoldOrder::Defined {
            partials: GRID_FOLD_PARTIALS,
            tree: HalvingTree,
            grid: None,
        } => {}
        other => panic!("GPU float order: {other:?}"),
    }
}

#[test]
fn metal_65536_metrics_float_reductions_use_parallel_multi_workgroup_folds() {
    use radix_kir::build::expr::mul;
    use radix_kir::ir::Stmt;
    use radix_kir::{KernelTier, NamedExtents, Size, VarId};
    use radix_kir_oracle::{Buffer, Memory, run};

    let target = Target::metal();
    let extents = NamedExtents::new().with("x", 0, 1).with("x", 1, 65_536);

    for op in [FoldOp::Sum, FoldOp::Product] {
        let mut s = spec(op, ScalarType::F32);
        s.determinism = Determinism::Bounded;
        s.combine = GridCombine::LastWorkgroup;
        let layout = grid_layout(&s, &target).expect("Metal float layout plans");
        assert!(!layout.canonical_float);
        assert_eq!(layout.block, u64::from(GRID_FOLD_PARTIALS));
        assert_eq!(layout.slot_count.eval(&extents).unwrap(), 256);
        assert!(matches!(
            grid_order(layout.canonical_float, None),
            FoldOrder::Defined {
                partials: GRID_FOLD_PARTIALS,
                tree: HalvingTree,
                grid: None,
            }
        ));

        let single_pass =
            super::build(&s, &target, KernelTier::Default).expect("single pass builds");
        radix_kir::validate(&single_pass, &target).expect("single pass validates");
        assert_eq!(single_pass.stages.len(), 1);
        assert_eq!(
            single_pass.stages[0].launch.workgroup,
            [
                Size::lit(u64::from(GRID_FOLD_PARTIALS)),
                Size::lit(1),
                Size::lit(1)
            ]
        );
        assert_eq!(
            single_pass.stages[0].launch.grid[0].eval(&extents).unwrap(),
            256
        );
        for stmt in &single_pass.stages[0].kernel().expect("kernel stage").body {
            if let Stmt::Fold(fold) = stmt {
                assert!(
                    matches!(
                        fold.order,
                        FoldOrder::Defined {
                            partials: GRID_FOLD_PARTIALS,
                            ..
                        }
                    ),
                    "expected 256-partial parallel fold, got {:?}",
                    fold.order
                );
            }
        }
    }

    // Computed metrics term (sum of squares over 65,536 elements) fuses without a `.terms` stage
    // and executes to bit-exact parity against the 256-partial defined grid fold.
    let mut sq_spec = spec(FoldOp::Sum, ScalarType::F32);
    sq_spec.determinism = Determinism::Bounded;
    sq_spec.combine = GridCombine::LastWorkgroup;
    let elem_var = VarId(super::TERM_VAR_BASE + 2);
    sq_spec.term = Some(super::TermStage {
        value: mul(
            radix_kir::Expr::Var(elem_var),
            radix_kir::Expr::Var(elem_var),
        ),
        coords: vec![VarId(super::TERM_VAR_BASE), VarId(super::TERM_VAR_BASE + 1)],
        element: elem_var,
        element_scalar: ScalarType::F32,
        element_lanes: 1,
        block: Vec::new(),
        value_scalar: ScalarType::F32,
        captures: Vec::new(),
    });
    let sq_program =
        super::build(&sq_spec, &target, KernelTier::Default).expect("sq metrics builds");
    radix_kir::validate(&sq_program, &target).expect("sq metrics validates");
    assert_eq!(sq_program.stages.len(), 1);
    assert!(
        sq_program
            .scratch
            .iter()
            .all(|scratch| scratch.name != "terms"),
        "expression metrics term must fuse without a terms scratch"
    );

    assert_eq!(
        sq_program.stages[0].launch.grid[0].eval(&extents).unwrap(),
        256
    );

    let oracle_n = 1_536;
    let values: Vec<f32> = (0..oracle_n)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.25)
        .collect();
    let terms: Vec<f32> = values.iter().map(|v| v * v).collect();
    let want = radix_kir::fold::defined_grid_fold(FoldOp::Sum, &terms, GRID_FOLD_PARTIALS, 6)
        .expect("defined grid fold");
    let mut memory = Memory::new()
        .with_buffer("x", Buffer::from_f32(&values))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 4))
        .with_extent("x", 0, 1)
        .with_extent("x", 1, oracle_n as u64);
    run(&sq_program, &mut memory).expect("oracle runs multi-workgroup metrics sum");
    assert_eq!(
        memory.buffer("out").unwrap().f32s()[0].to_bits(),
        want.to_bits()
    );
}

#[test]
fn an_integer_cpu_sum_is_not_a_canonical_float_fold() {
    let layout = grid_layout(&spec(FoldOp::Sum, ScalarType::I32), &Target::cranelift())
        .expect("an integer sum plans");
    // Only a float sum or product takes the canonical 1,024-element blocks.
    assert!(!layout.canonical_float);
    assert_eq!(layout.compute, ScalarType::I64);
    assert_eq!(layout.block, u64::from(GRID_FOLD_PARTIALS));
}

#[test]
fn a_d64_sum_is_the_two_word_layout() {
    let mut decimal = spec(FoldOp::Sum, ScalarType::I64);
    decimal.value = crate::lane::ReduceValue::D64;
    let layout = grid_layout(&decimal, &Target::metal()).expect("a d64 sum plans");
    assert!(layout.decimal_sum);
    assert_eq!(layout.compute, ScalarType::I64);

    let plain = grid_layout(&spec(FoldOp::Max, ScalarType::I64), &Target::metal())
        .expect("an integer max plans");
    assert!(!plain.decimal_sum);
}

#[test]
fn only_a_float_fold_has_a_float_compute_type() {
    assert_eq!(fold_type(ScalarType::F32), Some(ScalarType::F32));
    assert_eq!(fold_type(ScalarType::I8), Some(ScalarType::I64));
    assert_eq!(fold_type(ScalarType::U16), Some(ScalarType::U64));
    // A storage-only or raw-bits element cannot fold.
    assert_eq!(fold_type(ScalarType::F16), None);
    assert_eq!(fold_type(ScalarType::B32), None);
}

#[test]
fn an_exact_grouped_sum_iterates_the_wide_source_count() {
    let mut grouped = spec(FoldOp::Sum, ScalarType::F32);
    grouped.group = Some(crate::scan::ScanGroup {
        axes: vec![crate::scan::KeyAxis {
            min: 0,
            extent: 2,
            coords: vec![VarId(crate::scan::KEY_VAR_BASE)],
            block: Vec::new(),
            value: Expr::Var(VarId(crate::scan::KEY_VAR_BASE)),
        }],
    });
    // A source count that a 32-bit loop bound cannot hold.
    let count = (1u64 << 32) + 4;
    grouped.count = Size::lit(count);
    let program = super::build_exact_grouped_sum(
        &grouped,
        1,
        &Target::cranelift(),
        KernelTier::Default,
        false,
        &super::ExactBucketPlan::FullScan,
    )
    .expect("an oversized exact grouped sum plans");
    let kernel = program.stages[0].kernel().expect("exact stage");
    let Stmt::For { from, to, .. } = first_for(&kernel.body).expect("the source loop") else {
        unreachable!("first_for finds a for loop")
    };
    assert!(matches!(
        from,
        Expr::Const(Constant::Int {
            ty: ScalarType::U64,
            value: 0
        })
    ));
    // The loop bound is the count itself, never its low 32 bits.
    let Expr::Var(bound_var) = to else {
        panic!("a bound variable, not {:?}", to)
    };
    let bound = kernel.body.iter().find_map(|stmt| match stmt {
        Stmt::Let { var, value } if var == bound_var => Some(value),
        _ => None,
    });
    assert!(matches!(
        bound,
        Some(Expr::Const(Constant::Int {
            ty: ScalarType::U64,
            value
        })) if *value == i128::from(count)
    ));
}

fn first_for(block: &[Stmt]) -> Option<&Stmt> {
    for stmt in block {
        match stmt {
            Stmt::For { .. } => return Some(stmt),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(found) = first_for(then_block).or_else(|| first_for(else_block)) {
                    return Some(found);
                }
            }
            Stmt::Loop { body } => {
                if let Some(found) = first_for(body) {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

#[test]
fn the_cell_policy_decides_only_an_integer_result() {
    let value = lit_u32(7);

    let mut integer = spec(FoldOp::Sum, ScalarType::I32);
    integer.output_elem = ScalarType::I8;
    integer.output_policy = StorePolicy::Saturating;
    let (landed, policy) = landing(&integer, value.clone(), ScalarType::I64);
    assert_eq!(landed, value);
    assert_eq!(policy, StorePolicy::Saturating);

    let mut float = spec(FoldOp::Sum, ScalarType::F32);
    float.output_elem = ScalarType::F64;
    let (landed, policy) = landing(&float, value.clone(), ScalarType::F32);
    assert_ne!(landed, value, "a float result is cast to the cell type");
    assert_eq!(policy, StorePolicy::Plain);

    let mut scratch = spec(FoldOp::Sum, ScalarType::I32);
    scratch.out_index = OutIndex::Scratch;
    scratch.output_policy = StorePolicy::Wrapping;
    let (landed, policy) = landing(&scratch, value.clone(), ScalarType::I64);
    assert_eq!(landed, value);
    assert_eq!(policy, StorePolicy::Plain);
}

#[test]
fn wgsl_float_grid_sum_uses_u32_indexing_and_matches_oracle() {
    let mut sum = spec(FoldOp::Sum, ScalarType::F32);
    sum.count = Size::extent("x", 0);
    let wgsl = Target::wgsl();
    let program = super::build(&sum, &wgsl, KernelTier::Default).expect("WGSL grid sum builds");
    radix_kir::validate(&program, &wgsl).expect("WGSL grid sum validates");
    let dumped = radix_kir::dump::dump(&program);
    assert!(
        !dumped.contains("u64") && !dumped.contains("i64"),
        "expected no 64-bit integer ops in WGSL grid sum:\n{dumped}"
    );
    assert!(
        !radix_kir::capability::required(&program)
            .iter()
            .any(|need| need.feature == radix_kir::capability::Feature::Int64),
        "WGSL grid sum must not require Feature::Int64"
    );

    for len in [5_usize, 513_usize] {
        let input: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.25) - 1.5).collect();
        let expected: f32 = input.iter().sum();
        let mut memory = radix_kir_oracle::Memory::new()
            .with_buffer("x", radix_kir_oracle::Buffer::from_f32(&input))
            .with_buffer("out", radix_kir_oracle::Buffer::zeroed(ScalarType::F32, 1))
            .with_extent("x", 0, len as u64);
        radix_kir_oracle::run(&program, &mut memory).expect("oracle runs WGSL grid sum");
        let actual = memory.buffer("out").expect("out buffer").f32s()[0];
        assert!(
            (actual - expected).abs() < 1e-2,
            "len={len}: {actual} != {expected}"
        );
    }

    // Unsafe partial caps (`16_776_960.div_ceil(1029) * 1029 * 256 > 2^32`) and
    // oversized counts fall back to U64 instead of wrapping u32.
    let mut unsafe_cap = Target::wgsl();
    unsafe_cap.fill.grid_partial_cap = 1029;
    let layout = grid_layout(&sum, &unsafe_cap).expect("layout");
    let plan = super::TermPlan {
        fused: None,
        stmt_fused: false,
        terms: None,
    };
    assert!(super::grid_index_word(&sum, &layout, &plan, &unsafe_cap) == super::IndexWord::U64);

    let mut oversized = sum.clone();
    oversized.count = Size::lit(u64::from(u32::MAX) + 1);
    let oversized_layout = grid_layout(&oversized, &wgsl).expect("oversized layout");
    assert!(
        super::grid_index_word(&oversized, &oversized_layout, &plan, &wgsl)
            == super::IndexWord::U64
    );
    assert!(
        super::grid_index_word(
            &sum,
            &grid_layout(&sum, &Target::metal()).unwrap(),
            &plan,
            &Target::metal()
        ) == super::IndexWord::U64
    );
}
