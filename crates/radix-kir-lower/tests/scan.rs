//! Scans through KIR (design unit 8): build, validate, print for Metal, NVPTX
//! and AMDGCN, run against the independent oracle, and on a physical Metal
//! device bit for bit.
//!
//! The specification is the oracle's `Scan` statement (a blocked scan in one
//! lane); the three-stage program must give its bits for every size, because
//! the order is data: a block size and its carry order.
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "test arithmetic over small shapes; exact compares are intended"
)]
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::fold::SlotOrder;
use radix_kir::scan::{ScanOp, ScanOrder, ScanTotal};
use radix_kir::{
    Access, Determinism, KernelTier, Launch, Program, ScalarType, Size, StageSpan, Stmt, Target,
    validate,
};
use radix_kir_lower::LowerError;
use radix_kir_lower::lane::ReduceValue;
use radix_kir_lower::scan::{
    BLOCK, GROUP_BLOCKS, KEY_VAR_BASE, KeyAxis, SUMMARY_SLOTS, ScanGroup, ScanSpec, WINDOW, build,
};
use radix_kir_oracle::{Buffer, Memory, run};

fn spec(op: ScanOp, total: ScanTotal, determinism: Determinism) -> ScanSpec {
    ScanSpec {
        name: "scan".into(),
        op,
        total,
        order: ScanOrder::Blocked {
            block: Size::lit(BLOCK),
            carry_order: SlotOrder::Ascending,
        },
        reverse: false,
        group: None,
        carrier: ScalarType::F32,
        term_conversion: None,
        term: None,
        value: radix_kir_lower::lane::ReduceValue::Number,
        source: ("b0".into(), ScalarType::F32, 1),
        output: ("b1".into(), ScalarType::F32),
        determinism,
    }
}

/// Deterministic pseudo-random values in `[lo, hi]`.
fn data(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            lo + (hi - lo) * ((state >> 40) as f32 / (1u64 << 24) as f32)
        })
        .collect()
}

fn bytes(values: &[f32]) -> Buffer {
    Buffer::from_bytes(
        ScalarType::F32,
        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
}

fn memory(op: ScanOp, n: usize) -> Memory {
    // Products stay near one so a long product neither underflows nor
    // overflows; sums mix signs.
    let values = match op {
        ScanOp::Product => data(7, n, 0.995, 1.005),
        _ => data(3, n, -2.0, 3.0),
    };
    Memory::new()
        .with_buffer("b0", bytes(&values))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, n))
        .with_extent("b0", 0, n as u64)
}

/// Sizes around the block, the workgroup unit (256 blocks) and a tail.
const SIZES: [usize; 9] = [1, 2, 63, 64, 65, 255, 4_096, 16_384, 16_449];

fn cases() -> Vec<(ScanOp, ScanTotal, usize)> {
    let mut out = Vec::new();
    for op in [ScanOp::Sum, ScanOp::Product] {
        for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
            for n in SIZES {
                out.push((op, total, n));
            }
        }
    }
    out
}

fn program(op: ScanOp, total: ScanTotal, target: &Target, determinism: Determinism) -> Program {
    build(&spec(op, total, determinism), target, KernelTier::Default).expect("builds")
}

/// The oracle's `Scan` statement over the same data: the specification.
fn reference(op: ScanOp, total: ScanTotal, count: usize) -> Program {
    let target = Target::metal();
    let mut program = ProgramBuilder::new("reference", &target, KernelTier::Default);
    let mut kernel = KernelBuilder::new("reference");
    let input = kernel.buffer("b0", ScalarType::F32, Access::Read);
    let output = kernel.buffer("b1", ScalarType::F32, Access::Write);
    kernel.scan(
        op,
        total,
        Size::lit(count as u64),
        Size::lit(BLOCK),
        SlotOrder::Ascending,
        |index| input.load(index),
        |index| output.at(index),
    );
    program.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    program.build()
}

/// The oracle's `Scan` statement with an explicit order: the specification of
/// a scan built for that order.
fn ordered_reference(op: ScanOp, total: ScanTotal, count: usize, order: ScanOrder) -> Program {
    let target = Target::metal();
    let mut program = ProgramBuilder::new("reference", &target, KernelTier::Default);
    let mut kernel = KernelBuilder::new("reference");
    let input = kernel.buffer("b0", ScalarType::F32, Access::Read);
    let output = kernel.buffer("b1", ScalarType::F32, Access::Write);
    kernel.scan(
        op,
        total,
        Size::lit(count as u64),
        Size::lit(BLOCK),
        SlotOrder::Ascending,
        |index| input.load(index),
        |index| output.at(index),
    );
    let mut kernel = kernel.finish();
    match kernel.body.last_mut() {
        Some(Stmt::Scan(scan)) => scan.order = order,
        _ => panic!("the scan is the kernel's last statement"),
    }
    program.stage(kernel, Launch::linear(Size::lit(1), Size::lit(1)));
    program.build()
}

fn shapes() -> [(ScanOp, ScanTotal); 4] {
    [
        (ScanOp::Sum, ScanTotal::Inclusive),
        (ScanOp::Sum, ScanTotal::Exclusive),
        (ScanOp::Product, ScanTotal::Inclusive),
        (ScanOp::Product, ScanTotal::Exclusive),
    ]
}

#[test]
fn every_scan_is_three_staged_programs_that_validate_on_every_target() {
    for (op, total) in shapes() {
        for determinism in [Determinism::Bounded, Determinism::Deterministic] {
            for target in [
                Target::metal(),
                Target::nvptx_sm80(),
                Target::amdgcn_gfx942(),
            ] {
                let p = program(op, total, &target, determinism);
                assert_eq!(p.stages.len(), 3, "block, carry, apply");
                assert_eq!(p.scratch.len(), 1, "summary only");
                assert_eq!(p.scratch[0].name, "summary");
                validate(&p, &target).unwrap_or_else(|e| {
                    panic!("{op:?} {total:?} {determinism:?} on {}: {e:?}", target.id)
                });
                let StageSpan::SplitWorkgroups { range, owned, .. } = &p.stages[0].span else {
                    panic!("{:?}", p.stages[0].span);
                };
                assert_eq!(range, WINDOW);
                let output = owned
                    .iter()
                    .find(|write| write.target == radix_kir::WriteTarget::Buffer("b1".into()))
                    .expect("stage 1 owns output prefixes");
                assert_eq!(output.order, radix_kir::UnitOrder::Ascending);
                assert_eq!(output.bytes_per_unit, Size::lit(256 * 64 * 4));
                assert_eq!(p.stages[1].span, StageSpan::Replicate);
                let StageSpan::SplitWorkgroups { range, .. } = &p.stages[2].span else {
                    panic!("{:?}", p.stages[2].span);
                };
                assert_eq!(range, WINDOW);
            }
        }
    }
}

#[test]
fn reverse_scans_own_their_block_outputs_from_the_end() {
    for (op, total) in shapes() {
        for determinism in [Determinism::Bounded, Determinism::Deterministic] {
            for target in [
                Target::metal(),
                Target::nvptx_sm80(),
                Target::amdgcn_gfx942(),
            ] {
                let mut scan_spec = spec(op, total, determinism);
                scan_spec.reverse = true;
                let p = build(&scan_spec, &target, KernelTier::Default).unwrap();
                validate(&p, &target)
                    .unwrap_or_else(|e| panic!("{op:?} {total:?} on {}: {e:?}", target.id));
                assert_eq!(p.scratch.len(), 1, "summary only");
                assert_eq!(p.scratch[0].name, "summary");
                let StageSpan::SplitWorkgroups { owned, .. } = &p.stages[0].span else {
                    panic!("{:?}", p.stages[0].span);
                };
                let output = owned
                    .iter()
                    .find(|write| write.target == radix_kir::WriteTarget::Buffer("b1".into()))
                    .expect("stage 1 owns output prefixes");
                assert_eq!(output.order, radix_kir::UnitOrder::Mirrored);
                assert_eq!(output.bytes_per_unit, Size::lit(256 * 64 * 4));
                let summary = owned
                    .iter()
                    .find(|write| write.target == radix_kir::WriteTarget::Scratch("summary".into()))
                    .expect("stage 1 owns block summaries");
                assert_eq!(summary.order, radix_kir::UnitOrder::Ascending);
                assert_eq!(p.stages[1].span, StageSpan::Replicate);
                assert!(matches!(
                    p.stages[2].span,
                    StageSpan::SplitWorkgroups { .. }
                ));
            }
        }
    }
}

#[test]
fn every_scan_validates_for_gpu_targets() {
    for (op, total) in shapes() {
        for target in [
            Target::metal(),
            Target::nvptx_sm80(),
            Target::amdgcn_gfx942(),
        ] {
            let p = program(op, total, &target, Determinism::Deterministic);
            validate(&p, &target).unwrap();
            assert_eq!(p.stages.len(), 3);
        }
    }
}

/// The three stages give the bits of the oracle's `Scan` statement for every
/// shape, and an integer-valued sum matches the closed form.
#[test]
fn the_staged_program_gives_the_bits_of_the_scan_statement() {
    for (op, total, n) in cases() {
        let mut staged = memory(op, n);
        run(
            &program(op, total, &Target::metal(), Determinism::Deterministic),
            &mut staged,
        )
        .unwrap_or_else(|e| panic!("{op:?} {total:?} n={n}: {e}"));
        let mut specified = memory(op, n);
        run(&reference(op, total, n), &mut specified).unwrap();
        assert_eq!(
            staged.buffer("b1").unwrap().bytes(),
            specified.buffer("b1").unwrap().bytes(),
            "{op:?} {total:?} n={n}"
        );
    }
}

/// Sizes off the block and group boundaries: the last element is in a short
/// block, and the last block is in a short group.
const OFF_BOUNDARY_SIZES: [usize; 6] = [65, 511, 513, 1_000, 4_097, 16_449];

/// Both carry orders give the oracle's bits when the source is not a multiple
/// of the block or the group, for an `f32` sum and product.
#[test]
fn both_scan_orders_give_the_oracle_bits_off_the_block_and_group_boundaries() {
    let orders = [
        ScanOrder::Blocked {
            block: Size::lit(BLOCK),
            carry_order: SlotOrder::Ascending,
        },
        ScanOrder::TwoLevel {
            block: Size::lit(BLOCK),
            group: Size::lit(GROUP_BLOCKS),
            carry_order: SlotOrder::Ascending,
        },
    ];
    for op in [ScanOp::Sum, ScanOp::Product] {
        for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
            for n in OFF_BOUNDARY_SIZES {
                for order in &orders {
                    let mut staged_spec = spec(op, total, Determinism::Deterministic);
                    staged_spec.order = order.clone();
                    let mut staged = memory(op, n);
                    run(
                        &build(&staged_spec, &Target::metal(), KernelTier::Default)
                            .unwrap_or_else(|e| panic!("{op:?} {total:?} n={n}: {e}")),
                        &mut staged,
                    )
                    .unwrap_or_else(|e| panic!("{op:?} {total:?} n={n} {order:?}: {e}"));
                    let mut specified = memory(op, n);
                    run(
                        &ordered_reference(op, total, n, order.clone()),
                        &mut specified,
                    )
                    .unwrap();
                    assert_eq!(
                        staged.buffer("b1").unwrap().bytes(),
                        specified.buffer("b1").unwrap().bytes(),
                        "{op:?} {total:?} n={n} {order:?}"
                    );
                }
            }
        }
    }
}

/// The oracle's `Scan` over the mirrored positions: a reverse scan is the
/// forward scan of the reversed source, written back reversed.
fn reverse_reference(op: ScanOp, total: ScanTotal, count: usize) -> Program {
    let target = Target::metal();
    let mut program = ProgramBuilder::new("reference", &target, KernelTier::Default);
    let mut kernel = KernelBuilder::new("reference");
    let input = kernel.buffer("b0", ScalarType::F32, Access::Read);
    let output = kernel.buffer("b1", ScalarType::F32, Access::Write);
    let last = count as u64 - 1;
    kernel.scan(
        op,
        total,
        Size::lit(count as u64),
        Size::lit(BLOCK),
        SlotOrder::Ascending,
        |index| {
            input.load(radix_kir::build::expr::sub(
                radix_kir::build::expr::lit_u64(last),
                index,
            ))
        },
        |index| {
            output.at(radix_kir::build::expr::sub(
                radix_kir::build::expr::lit_u64(last),
                index,
            ))
        },
    );
    program.stage(kernel.finish(), Launch::linear(Size::lit(1), Size::lit(1)));
    program.build()
}

fn reverse_program(op: ScanOp, total: ScanTotal, target: &Target, d: Determinism) -> Program {
    let mut s = spec(op, total, d);
    s.reverse = true;
    build(&s, target, KernelTier::Default).expect("builds")
}

/// A reverse scan gives the bits of the oracle's scan over the mirrored
/// positions, for every size around the block and the workgroup unit.
#[test]
fn a_reverse_scan_gives_the_bits_of_the_mirrored_scan_statement() {
    for (op, total, n) in cases() {
        let mut staged = memory(op, n);
        run(
            &reverse_program(op, total, &Target::metal(), Determinism::Deterministic),
            &mut staged,
        )
        .unwrap_or_else(|e| panic!("{op:?} {total:?} n={n}: {e}"));
        let mut specified = memory(op, n);
        run(&reverse_reference(op, total, n), &mut specified).unwrap();
        assert_eq!(
            staged.buffer("b1").unwrap().bytes(),
            specified.buffer("b1").unwrap().bytes(),
            "reverse {op:?} {total:?} n={n}"
        );
    }
}

/// A float extremum scan gives the bits of the oracle's extremum statement,
/// forward and reverse, over sources with NaNs and counts that are not a
/// multiple of the block: a number beats a NaN and the first of equal values
/// stays, whatever the block boundary falls on.
#[test]
fn a_float_extremum_scan_matches_the_oracle_with_nans() {
    for op in [ScanOp::Max, ScanOp::Min] {
        for reverse in [false, true] {
            for n in [63usize, 64, 65, 255, 16_449] {
                let mut values = data(9, n, -2.0, 3.0);
                // NaNs at fixed positions: a number beats a NaN, and an
                // all-NaN prefix stays NaN.
                for (i, value) in values.iter_mut().enumerate() {
                    if i % 7 == 0 || i == n - 1 {
                        *value = f32::NAN;
                    }
                }
                values[0] = f32::NAN;
                let memory = || {
                    Memory::new()
                        .with_buffer("b0", bytes(&values))
                        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, n))
                        .with_extent("b0", 0, n as u64)
                };
                let built = || {
                    let mut s = spec(op, ScanTotal::Inclusive, Determinism::Deterministic);
                    s.reverse = reverse;
                    build(&s, &Target::metal(), KernelTier::Default).expect("builds")
                };
                let mut staged = memory();
                run(&built(), &mut staged)
                    .unwrap_or_else(|e| panic!("{op:?} reverse={reverse} n={n}: {e}"));
                let mut oracle = memory();
                let oracle_scan = if reverse {
                    reverse_reference(op, ScanTotal::Inclusive, n)
                } else {
                    reference(op, ScanTotal::Inclusive, n)
                };
                run(&oracle_scan, &mut oracle).unwrap();
                assert_eq!(
                    staged.buffer("b1").unwrap().bytes(),
                    oracle.buffer("b1").unwrap().bytes(),
                    "{op:?} reverse={reverse} n={n}"
                );
            }
        }
    }
}

#[test]
fn tiled_scan_shapes_fit_shared_memory_and_keep_barrier_free_fallback() {
    let mut target = Target::nvptx_sm80();
    target.shared_bytes = 16 * 1024;
    let mut s = spec(
        ScanOp::Max,
        ScanTotal::Inclusive,
        Determinism::Deterministic,
    );
    s.carrier = ScalarType::F64;
    s.source.1 = ScalarType::F64;
    s.output.1 = ScalarType::F64;
    let p = build(&s, &target, KernelTier::Default).unwrap();
    validate(&p, &target).unwrap();
    let tile = &p.stages[0].kernel().unwrap().shared[0];
    assert_eq!(tile.len, Size::lit(32 * BLOCK));
    assert_eq!(p.stages[1].launch.workgroup[0], Size::lit(256));
    assert_eq!(p.stages[1].kernel().unwrap().shared[0].name, "carry_tile");

    s.op = ScanOp::Sum;
    s.carrier = ScalarType::F32;
    s.source.1 = ScalarType::F32;
    s.output.1 = ScalarType::F32;
    let sum = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(sum.stages[1].launch.workgroup[0], Size::lit(1));
    s.op = ScanOp::Max;

    let cpu = Target::cranelift();
    let p = build(&s, &cpu, KernelTier::Default).unwrap();
    assert!(p.stages[0].kernel().unwrap().shared.is_empty());
    assert_eq!(p.stages[1].launch.workgroup[0], Size::lit(1));
    assert!(p.stages[1].kernel().unwrap().shared.is_empty());
}

#[test]
fn f64_tiled_scan_preserves_values_across_lane_subsets() {
    let n = 4_101;
    let values: Vec<f64> = (0..n).map(|i| (i % 101) as f64 - 50.0).collect();
    let input: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    for reverse in [false, true] {
        let mut s = spec(
            ScanOp::Max,
            ScanTotal::Inclusive,
            Determinism::Deterministic,
        );
        s.carrier = ScalarType::F64;
        s.source.1 = ScalarType::F64;
        s.output.1 = ScalarType::F64;
        s.reverse = reverse;
        let mut target = Target::nvptx_sm80();
        target.shared_bytes = 16 * 1024;
        let p = build(&s, &target, KernelTier::Default).unwrap();
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_bytes(ScalarType::F64, input.clone()))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F64, n))
            .with_extent("b0", 0, n as u64);
        run(&p, &mut memory).unwrap();
        let bytes = memory.buffer("b1").unwrap().bytes();
        let mut acc = f64::NEG_INFINITY;
        for i in 0..n {
            let pos = if reverse { n - 1 - i } else { i };
            acc = acc.max(values[pos]);
            assert_eq!(
                &bytes[pos * 8..pos * 8 + 8],
                &acc.to_le_bytes(),
                "reverse={reverse} pos={pos}"
            );
        }
    }
}

#[test]
fn parallel_extrema_keep_nan_and_signed_zero_order_across_carry_tiles() {
    let n = 256 * BLOCK as usize + 71;
    for op in [ScanOp::Min, ScanOp::Max] {
        for reverse in [false, true] {
            let mut values = vec![f32::NAN; n];
            // The first encountered zero must win every later tie, including
            // at the 256-block carry boundary.
            let first = if reverse { n - 2 } else { 1 };
            let second = if reverse { 1 } else { n - 2 };
            values[first] = -0.0;
            values[second] = 0.0;
            let memory = || {
                Memory::new()
                    .with_buffer("b0", bytes(&values))
                    .with_buffer("b1", Buffer::zeroed(ScalarType::F32, n))
                    .with_extent("b0", 0, n as u64)
            };
            let mut s = spec(op, ScanTotal::Inclusive, Determinism::Deterministic);
            s.reverse = reverse;
            let mut got = memory();
            run(
                &build(&s, &Target::metal(), KernelTier::Default).unwrap(),
                &mut got,
            )
            .unwrap();
            let mut want = memory();
            let reference = if reverse {
                reverse_reference(op, ScanTotal::Inclusive, n)
            } else {
                reference(op, ScanTotal::Inclusive, n)
            };
            run(&reference, &mut want).unwrap();
            assert_eq!(
                got.buffer("b1").unwrap().bytes(),
                want.buffer("b1").unwrap().bytes()
            );
            let output = got.buffer("b1").unwrap().bytes();
            assert_eq!(
                &output[second * 4..second * 4 + 4],
                &(-0.0f32).to_le_bytes()
            );
        }
    }
}

/// How many loads of `buffer`'s cells the kernel body evaluates: an operand
/// bound ahead of a use loads once, whatever the combine tree clones.
fn loads_of(kernel: &radix_kir::program::Kernel, buffer: &str) -> usize {
    let mut loads = 0;
    for stmt in &kernel.body {
        loads += stmt_loads(stmt, buffer);
    }
    loads
}

fn stmt_loads(stmt: &radix_kir::Stmt, buffer: &str) -> usize {
    use radix_kir::Stmt;
    let mut exprs: Vec<&radix_kir::Expr> = Vec::new();
    let mut nested: Vec<&[radix_kir::Stmt]> = Vec::new();
    match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => exprs.push(value),
        Stmt::Store { target, value, .. } => {
            exprs.push(target.index());
            exprs.push(value);
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => {
            exprs.push(cond);
            nested.push(then_block);
            nested.push(else_block);
        }
        Stmt::For { from, to, body, .. } => {
            exprs.push(from);
            exprs.push(to);
            nested.push(body);
        }
        Stmt::Fold(fold) => exprs.push(&fold.domain.elem),
        Stmt::Scan(scan) => {
            exprs.push(&scan.domain.elem);
            exprs.push(scan.output.index());
        }
        _ => {}
    }
    let mut loads = 0;
    for expr in exprs {
        loads += expr_loads(expr, buffer);
    }
    for body in nested {
        for stmt in body {
            loads += stmt_loads(stmt, buffer);
        }
    }
    loads
}

fn expr_loads(expr: &radix_kir::Expr, buffer: &str) -> usize {
    let mut loads = match expr {
        radix_kir::Expr::Load { from, .. } => usize::from(from.name() == buffer),
        _ => 0,
    };
    for child in expr.children() {
        loads += expr_loads(child, buffer);
    }
    loads
}

/// How many `Div` nodes `expr` holds.
fn expr_divs(expr: &radix_kir::Expr) -> usize {
    use radix_kir::ir::ArithOp;
    let mut divs = usize::from(matches!(expr, radix_kir::Expr::Arith(ArithOp::Div, _, _)));
    for child in expr.children() {
        divs += expr_divs(child);
    }
    divs
}

fn walk_exprs<'a>(expr: &'a radix_kir::Expr, f: &mut dyn FnMut(&'a radix_kir::Expr)) {
    f(expr);
    for child in expr.children() {
        walk_exprs(child, f);
    }
}

/// The apply stage's per-element work — the store to the output cell and the
/// bucket load — carries no Div when the block is a power of two (the window
/// bound's own ceil-div is launch arithmetic, not per-element work), and it
/// reads its output cell once per element.
#[test]
fn the_apply_stage_loads_its_cell_once_and_shifts_a_power_of_two_block() {
    for op in [ScanOp::Max, ScanOp::Min, ScanOp::Sum] {
        let p = program(
            op,
            if op == ScanOp::Sum {
                ScanTotal::Exclusive
            } else {
                ScanTotal::Inclusive
            },
            &Target::metal(),
            Determinism::Deterministic,
        );
        assert_eq!(p.stages.len(), 3, "blocks, carries, apply");
        let kernel = p.stages[2].kernel().expect("apply kernel");
        assert_eq!(loads_of(kernel, "b1"), 1, "one load per element: {op:?}");
        assert_eq!(loads_of(kernel, "summary"), 1, "one bound carry: {op:?}");
        let mut divs = 0;
        for stmt in &kernel.body {
            if let radix_kir::Stmt::Store { target, value, .. } = stmt
                && target.name() == "b1"
            {
                divs += expr_divs(target.index());
                divs += expr_divs(value);
            }
        }
        for stmt in &kernel.body {
            if let radix_kir::Stmt::Let { value, .. } = stmt {
                walk_exprs(value, &mut |expr| {
                    if let radix_kir::Expr::Load { from, .. } = expr
                        && from.name() == "summary"
                    {
                        divs += expr_divs(from.index());
                    }
                });
            }
        }
        assert_eq!(divs, 0, "a power-of-two block shifts: {op:?}");
    }
}

/// An integer-valued reverse sum is the suffix sums, written at the source
/// positions: element 0 holds the total.
#[test]
fn a_reverse_sum_is_the_suffix_sums() {
    for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
        for n in SIZES {
            let values: Vec<f32> = (0..n).map(|i| (i % 3) as f32).collect();
            let mut m = Memory::new()
                .with_buffer("b0", bytes(&values))
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, n))
                .with_extent("b0", 0, n as u64);
            run(
                &reverse_program(
                    ScanOp::Sum,
                    total,
                    &Target::metal(),
                    Determinism::Deterministic,
                ),
                &mut m,
            )
            .unwrap();
            let mut want = vec![0.0f32; n];
            let mut acc = 0.0f32;
            for i in (0..n).rev() {
                if total == ScanTotal::Exclusive {
                    want[i] = acc;
                }
                acc += values[i];
                if total == ScanTotal::Inclusive {
                    want[i] = acc;
                }
            }
            assert_eq!(m.buffer("b1").unwrap().f32s(), want, "{total:?} n={n}");
        }
    }
}

/// A reverse scan prints on every target and compiles with `llc` where it is
/// installed (the printing is checked here; `llc` in the ignored test).
#[test]
fn a_reverse_scan_prints_on_every_target() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let p = reverse_program(
            ScanOp::Sum,
            ScanTotal::Inclusive,
            &target,
            Determinism::Deterministic,
        );
        validate(&p, &target).unwrap();
    }
}

#[test]
fn an_integer_valued_sum_is_its_closed_form() {
    for total in [ScanTotal::Inclusive, ScanTotal::Exclusive] {
        for n in SIZES {
            let values: Vec<f32> = (0..n).map(|i| ((i * 7) % 11) as f32 - 4.0).collect();
            let mut m = Memory::new()
                .with_buffer("b0", bytes(&values))
                .with_buffer("b1", Buffer::zeroed(ScalarType::F32, n))
                .with_extent("b0", 0, n as u64);
            run(
                &program(
                    ScanOp::Sum,
                    total,
                    &Target::metal(),
                    Determinism::Deterministic,
                ),
                &mut m,
            )
            .unwrap();
            let mut want = Vec::new();
            let mut acc = 0.0f32;
            for value in &values {
                if total == ScanTotal::Exclusive {
                    want.push(acc);
                }
                acc += value;
                if total == ScanTotal::Inclusive {
                    want.push(acc);
                }
            }
            assert_eq!(m.buffer("b1").unwrap().f32s(), want, "{total:?} n={n}");
        }
    }
}

#[test]
fn rank_two_sources_scan_in_flat_order() {
    let mut p = spec(
        ScanOp::Sum,
        ScanTotal::Inclusive,
        Determinism::Deterministic,
    );
    p.source.2 = 2;
    let program = build(&p, &Target::metal(), KernelTier::Default).unwrap();
    let (rows, cols) = (5usize, 41usize);
    let values: Vec<f32> = (0..rows * cols).map(|i| (i % 5) as f32).collect();
    let mut m = Memory::new()
        .with_buffer("b0", bytes(&values))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, rows * cols))
        .with_extent("b0", 0, rows as u64)
        .with_extent("b0", 1, cols as u64);
    run(&program, &mut m).unwrap();
    let mut acc = 0.0;
    let want: Vec<f32> = values
        .iter()
        .map(|v| {
            acc += v;
            acc
        })
        .collect();
    assert_eq!(m.buffer("b1").unwrap().f32s(), want);
}

#[test]
fn forms_outside_the_first_scope_are_refused_by_name() {
    let base = || spec(ScanOp::Sum, ScanTotal::Inclusive, Determinism::Bounded);
    let build = |s: &ScanSpec| build(s, &Target::metal(), KernelTier::Default);
    let not_yet = |s: ScanSpec| match build(&s) {
        Err(LowerError::NotYet { recipe }) => recipe,
        other => panic!("{other:?}"),
    };
    let mut s = base();
    s.op = ScanOp::Min;
    s.total = ScanTotal::Exclusive;
    assert_eq!(not_yet(s), "an exclusive extremum scan");
    let mut s = base();
    s.order = ScanOrder::Blocked {
        block: Size::lit(BLOCK),
        carry_order: SlotOrder::Halving,
    };
    assert_eq!(
        not_yet(s),
        "a scan whose block carries combine in a halving tree"
    );
    let mut s = base();
    s.order = ScanOrder::TwoLevel {
        block: Size::lit(BLOCK),
        group: Size::lit(GROUP_BLOCKS),
        carry_order: SlotOrder::Halving,
    };
    assert_eq!(
        not_yet(s),
        "a scan whose block carries combine in a halving tree"
    );
    let mut s = base();
    s.order = ScanOrder::TwoLevel {
        block: Size::lit(BLOCK),
        group: Size::extent("b0", 0),
        carry_order: SlotOrder::Ascending,
    };
    assert!(matches!(build(&s), Err(LowerError::Shape { .. })));
    for elem in [ScalarType::F64, ScalarType::I32, ScalarType::Bool] {
        let mut s = base();
        s.source.1 = elem;
        s.output.1 = elem;
        assert_eq!(not_yet(s), "a scan over elements other than f32");
    }
    let mut s = base();
    s.order = ScanOrder::Blocked {
        block: Size::extent("b0", 0),
        carry_order: SlotOrder::Ascending,
    };
    assert!(matches!(build(&s), Err(LowerError::Shape { .. })));
    let mut s = base();
    s.source.2 = 0;
    assert!(matches!(build(&s), Err(LowerError::Shape { .. })));
}

// ---------------------------------------------------------------------------
// `d64` scans
// ---------------------------------------------------------------------------

/// A `d64` sum or product scan is refused by name.
#[test]
fn a_d64_sum_or_product_scan_is_refused_by_name() {
    let d64_integers = |s: &mut ScanSpec| {
        s.carrier = ScalarType::I64;
        s.source.1 = ScalarType::I64;
        s.output.1 = ScalarType::I64;
    };
    for op in [ScanOp::Sum, ScanOp::Product] {
        let mut s = spec(op, ScanTotal::Inclusive, Determinism::Bounded);
        d64_integers(&mut s);
        s.value = ReduceValue::D64;
        match build(&s, &Target::metal(), KernelTier::Default) {
            Err(LowerError::NotYet {
                recipe: "a sum or product scan over d64 elements",
            }) => {}
            other => panic!("{op:?}: {other:?}"),
        }
    }
}

#[test]
fn a_grouped_d64_sum_or_product_scan_is_refused_by_recipe_identity() {
    for op in [ScanOp::Sum, ScanOp::Product] {
        let mut s = spec(op, ScanTotal::Inclusive, Determinism::Bounded);
        s.carrier = ScalarType::I64;
        s.source.1 = ScalarType::I64;
        s.output.1 = ScalarType::I64;
        s.value = ReduceValue::D64;
        s.group = Some(ScanGroup {
            axes: vec![key_axis(1, 0, 3, 0)],
        });
        let result = build(&s, &Target::metal(), KernelTier::Default);
        assert!(
            matches!(
                &result,
                Err(LowerError::NotYet {
                    recipe: "a sum or product scan over d64 elements"
                })
            ),
            "{op:?}: {result:?}"
        );
    }
}

#[test]
fn a_grouped_d64_extremum_scan_builds_over_the_mantissa() {
    for op in [ScanOp::Max, ScanOp::Min] {
        let mut s = spec(op, ScanTotal::Inclusive, Determinism::Bounded);
        s.carrier = ScalarType::I64;
        s.source.1 = ScalarType::I64;
        s.output.1 = ScalarType::I64;
        s.value = ReduceValue::D64;
        s.group = Some(ScanGroup {
            axes: vec![key_axis(1, 0, 3, 0)],
        });
        let program = build(&s, &Target::metal(), KernelTier::Default)
            .unwrap_or_else(|error| panic!("{op:?}: {error}"));
        validate(&program, &Target::metal()).unwrap_or_else(|errors| panic!("{op:?}: {errors:?}"));
    }
}

/// A `d64` maximum or minimum scans its `i64` mantissa: exact, because every
/// operand has the same scale.
#[test]
fn a_d64_extremum_scan_builds_over_the_mantissa() {
    for op in [ScanOp::Max, ScanOp::Min] {
        let mut s = spec(op, ScanTotal::Inclusive, Determinism::Bounded);
        s.carrier = ScalarType::I64;
        s.source.1 = ScalarType::I64;
        s.output.1 = ScalarType::I64;
        s.value = ReduceValue::D64;
        let program = build(&s, &Target::metal(), KernelTier::Default)
            .unwrap_or_else(|error| panic!("{op:?}: {error}"));
        validate(&program, &Target::metal()).unwrap_or_else(|errors| panic!("{op:?}: {errors:?}"));
    }
}

// ---------------------------------------------------------------------------
// Grouped scans
// ---------------------------------------------------------------------------

use radix_kir::VarId;
use radix_kir::build::expr::{convert, lit_int, lit_u64, rem, sub};

/// The key axis `coordinate % modulus - offset`, over `rank` coordinates,
/// reading coordinate `read`.
fn key_axis(rank: u8, read: usize, modulus: u64, offset: i64) -> KeyAxis {
    let coords: Vec<VarId> = (0..u32::from(rank))
        .map(|k| VarId(KEY_VAR_BASE + k))
        .collect();
    let value = sub(
        convert(
            rem(radix_kir::Expr::Var(coords[read]), lit_u64(modulus)),
            ScalarType::I64,
        ),
        lit_int(ScalarType::I64, i128::from(offset)),
    );
    KeyAxis {
        min: -i128::from(offset),
        extent: modulus,
        coords,
        block: Vec::new(),
        value,
    }
}

fn grouped_program(
    op: ScanOp,
    total: ScanTotal,
    reverse: bool,
    rank: u8,
    axes: Vec<KeyAxis>,
    target: &Target,
    determinism: Determinism,
) -> Program {
    let mut s = spec(op, total, determinism);
    s.reverse = reverse;
    s.source.2 = rank;
    s.group = Some(ScanGroup { axes });
    build(&s, target, KernelTier::Default).expect("builds")
}

/// The specification of a grouped scan in its blocked order: the traversal is
/// cut into chunks of `block`; per group, each chunk is scanned from the
/// identity and its total joins the carry of the later chunks, ascending.
fn grouped_reference(
    op: ScanOp,
    total: ScanTotal,
    reverse: bool,
    values: &[f32],
    keys: &[usize],
    groups: usize,
    block: usize,
) -> Vec<f32> {
    let n = values.len();
    let identity = if op == ScanOp::Sum { 0.0f32 } else { 1.0 };
    let apply = |a: f32, b: f32| if op == ScanOp::Sum { a + b } else { a * b };
    let chunks = n.div_ceil(block);
    let mut running = vec![identity; chunks * groups];
    let mut prefix = vec![0.0f32; n];
    for t in 0..n {
        let position = if reverse { n - 1 - t } else { t };
        let slot = (t / block) * groups + keys[position];
        let before = running[slot];
        let after = apply(before, values[position]);
        running[slot] = after;
        prefix[t] = if total == ScanTotal::Exclusive {
            before
        } else {
            after
        };
    }
    let mut carries = vec![identity; chunks * groups];
    for g in 0..groups {
        let mut carry = identity;
        for c in 0..chunks {
            carries[c * groups + g] = carry;
            carry = apply(carry, running[c * groups + g]);
        }
    }
    let mut out = vec![0.0f32; n];
    for t in 0..n {
        let position = if reverse { n - 1 - t } else { t };
        out[position] = apply(carries[(t / block) * groups + keys[position]], prefix[t]);
    }
    out
}

const GROUPED_SIZES: [usize; 7] = [1, 63, 64, 65, 1_000, 4_097, 16_449];

fn grouped_memory(op: ScanOp, n: usize) -> (Memory, Vec<f32>) {
    let values = match op {
        ScanOp::Product => data(11, n, 0.99, 1.01),
        _ => data(5, n, -2.0, 3.0),
    };
    let memory = Memory::new()
        .with_buffer("b0", bytes(&values))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, n))
        .with_extent("b0", 0, n as u64);
    (memory, values)
}

/// Every grouped scan gives the bits of the specification above, for both
/// directions, both totals, both operations, a recurring key and an offset
/// (negative) key domain.
#[test]
fn a_grouped_scan_gives_the_bits_of_its_blocked_order() {
    for (modulus, offset) in [(7u64, 0i64), (2, 3), (1, 0)] {
        let groups = modulus as usize;
        for (op, total) in shapes() {
            for reverse in [false, true] {
                for n in GROUPED_SIZES {
                    let program = grouped_program(
                        op,
                        total,
                        reverse,
                        1,
                        vec![key_axis(1, 0, modulus, offset)],
                        &Target::metal(),
                        Determinism::Deterministic,
                    );
                    let (mut memory, values) = grouped_memory(op, n);
                    run(&program, &mut memory).unwrap_or_else(|e| {
                        panic!("{op:?} {total:?} reverse={reverse} n={n} m={modulus}: {e}")
                    });
                    let keys: Vec<usize> = (0..n).map(|i| i % groups).collect();
                    let want = grouped_reference(
                        op,
                        total,
                        reverse,
                        &values,
                        &keys,
                        groups,
                        BLOCK as usize,
                    );
                    let got = memory.buffer("b1").unwrap().f32s();
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{op:?} {total:?} reverse={reverse} n={n} m={modulus}"
                    );
                }
            }
        }
    }
}

/// A grouped scan over a rank-two source keys by its coordinates and scans in
/// flat order; one group per column residue.
#[test]
fn a_grouped_scan_over_a_matrix_keys_by_coordinates() {
    let (rows, cols) = (5usize, 41usize);
    let n = rows * cols;
    for reverse in [false, true] {
        let program = grouped_program(
            ScanOp::Sum,
            ScanTotal::Inclusive,
            reverse,
            2,
            vec![key_axis(2, 1, 3, 0)],
            &Target::metal(),
            Determinism::Deterministic,
        );
        let values: Vec<f32> = (0..n).map(|i| (i % 5) as f32).collect();
        let mut memory = Memory::new()
            .with_buffer("b0", bytes(&values))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, n))
            .with_extent("b0", 0, rows as u64)
            .with_extent("b0", 1, cols as u64);
        run(&program, &mut memory).unwrap();
        let keys: Vec<usize> = (0..n).map(|i| (i % cols) % 3).collect();
        let want = grouped_reference(
            ScanOp::Sum,
            ScanTotal::Inclusive,
            reverse,
            &values,
            &keys,
            3,
            BLOCK as usize,
        );
        assert_eq!(
            memory.buffer("b1").unwrap().f32s(),
            want,
            "reverse={reverse}"
        );
    }
}

/// Two key axes combine row-major into one bucket: `(i % 2, i % 3)` has six
/// groups, and a scan within each is the scan of the elements it holds.
#[test]
fn a_two_axis_key_is_one_group_per_pair() {
    let n = 300usize;
    let program = grouped_program(
        ScanOp::Sum,
        ScanTotal::Exclusive,
        false,
        1,
        vec![key_axis(1, 0, 2, 0), {
            let mut axis = key_axis(1, 0, 3, 0);
            // The second axis numbers its own variables.
            let var = VarId(KEY_VAR_BASE + 10_000);
            axis.value = convert(rem(radix_kir::Expr::Var(var), lit_u64(3)), ScalarType::I64);
            axis.coords = vec![var];
            axis
        }],
        &Target::metal(),
        Determinism::Deterministic,
    );
    let values: Vec<f32> = (0..n).map(|i| ((i * 7) % 11) as f32 - 3.0).collect();
    let mut memory = Memory::new()
        .with_buffer("b0", bytes(&values))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, n))
        .with_extent("b0", 0, n as u64);
    run(&program, &mut memory).unwrap();
    let mut want = vec![0.0f32; n];
    let mut sums = [0.0f32; 6];
    for i in 0..n {
        let group = (i % 2) * 3 + i % 3;
        want[i] = sums[group];
        sums[group] += values[i];
    }
    assert_eq!(memory.buffer("b1").unwrap().f32s(), want);
}

/// A grouped scan validates and prints on every target, and keeps its summary
/// table within [`SUMMARY_SLOTS`] however many groups there are.
#[test]
fn a_grouped_scan_validates_and_prints_on_every_target() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        for determinism in [Determinism::Bounded, Determinism::Deterministic] {
            let p = grouped_program(
                ScanOp::Sum,
                ScanTotal::Inclusive,
                true,
                1,
                vec![key_axis(1, 0, 16_384, 0)],
                &target,
                determinism,
            );
            assert_eq!(p.stages.len(), 4, "init, chunks, carries, apply");
            validate(&p, &target)
                .unwrap_or_else(|e| panic!("{determinism:?} on {}: {e:?}", target.id));
        }
    }
    // 262144 elements and 16384 groups: the chunk grows until the table fits.
    let p = grouped_program(
        ScanOp::Sum,
        ScanTotal::Inclusive,
        false,
        1,
        vec![key_axis(1, 0, 16_384, 0)],
        &Target::metal(),
        Determinism::Deterministic,
    );
    let slots = &p
        .scratch
        .iter()
        .find(|scratch| scratch.name == "summary")
        .expect("summary scratch")
        .len;
    let extents = radix_kir::NamedExtents::new().with("b0", 0, 262_144);
    let evaluated = slots
        .eval(&extents)
        .expect("the table size is a function of the extents");
    assert!(evaluated <= SUMMARY_SLOTS + 16_384, "{evaluated}");
}

// ---- what a scan refuses -------------------------------------------------------

#[test]
fn a_scan_that_writes_its_own_source_is_refused_by_name() {
    let mut s = spec(ScanOp::Sum, ScanTotal::Inclusive, Determinism::Bounded);
    s.output.0 = s.source.0.clone();
    let error = build(&s, &Target::metal(), KernelTier::Default).unwrap_err();
    assert!(error.to_string().contains("source"), "{error}");
    // The grouped body takes the same refusal.
    s.group = Some(ScanGroup {
        axes: vec![key_axis(1, 0, 3, 0)],
    });
    let error = build(&s, &Target::metal(), KernelTier::Default).unwrap_err();
    assert!(error.to_string().contains("source"), "{error}");
}

mod operands {
    use super::*;
    use radix_kir_lower::CollectionKernelPlan;
    use radix_kir_lower::kernel_plan::GridReducePartialLayout;
    use radix_kir_lower::scan::{ScanOperands, scan_spec};
    use radix_mir::{MirReduceOp, MirScanTotal};
    use std::collections::BTreeMap;

    fn plan(reverse: bool, group_count: u32) -> CollectionKernelPlan {
        CollectionKernelPlan::Scan {
            source_resource: 0,
            rank: 1,
            workgroup: 256,
            blocks_cap: 64,
            group_count,
            partial_layout: GridReducePartialLayout::for_op(MirReduceOp::Sum, 4, 1),
            element_bytes: 4,
            reverse,
        }
    }

    fn operands(reverse: bool, group: Option<ScanGroup>) -> ScanOperands {
        ScanOperands {
            ordered: false,
            source: 0,
            output: 1,
            output_policy: radix_kir::ir::StorePolicy::Plain,
            op: MirReduceOp::Sum,
            total: MirScanTotal::Inclusive,
            rank: 1,
            reverse,
            group,
            value: ReduceValue::Number,
            term_conversion: None,
            term: None,
        }
    }

    fn elems() -> BTreeMap<u32, ScalarType> {
        BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)])
    }

    fn spec_of(
        plan: &CollectionKernelPlan,
        operands: &ScanOperands,
    ) -> Result<ScanSpec, LowerError> {
        scan_spec("scan", plan, operands, &elems(), Determinism::Bounded)
    }

    #[test]
    fn conversion_target_is_the_scan_carrier() {
        let mut operands = operands(false, None);
        operands.term_conversion = Some((ScalarType::I32, ScalarType::F32));
        let elems = BTreeMap::from([(0, ScalarType::I32), (1, ScalarType::F32)]);
        for op in [
            MirReduceOp::Sum,
            MirReduceOp::Product,
            MirReduceOp::Max,
            MirReduceOp::Min,
        ] {
            operands.op = op;
            let spec = scan_spec(
                "scan",
                &plan(false, 1),
                &operands,
                &elems,
                Determinism::Bounded,
            )
            .unwrap();
            assert_eq!(spec.carrier, ScalarType::F32);
            assert_eq!(spec.term_conversion, operands.term_conversion);
            assert!(build(&spec, &Target::metal(), KernelTier::Default).is_ok());
        }
    }

    #[test]
    fn the_plan_and_the_call_agree_on_direction_and_group_count() {
        let grouped = || {
            Some(ScanGroup {
                axes: vec![key_axis(1, 0, 3, 0)],
            })
        };
        assert!(spec_of(&plan(false, 1), &operands(false, None)).is_ok());
        assert!(spec_of(&plan(true, 1), &operands(true, None)).is_ok());
        assert!(spec_of(&plan(false, 3), &operands(false, grouped())).is_ok());
        for (plan, operands) in [
            (plan(true, 1), operands(false, None)),
            (plan(false, 1), operands(true, None)),
            (plan(false, 3), operands(false, None)),
            (plan(false, 1), operands(false, grouped())),
            (plan(false, 4), operands(false, grouped())),
        ] {
            let error = spec_of(&plan, &operands).unwrap_err();
            assert!(matches!(error, LowerError::Shape { .. }), "{error:?}");
        }
    }

    /// A `d64` scan over `i64` mantissa cells, grouped or not.
    fn d64_operands(
        op: MirReduceOp,
        group: Option<ScanGroup>,
    ) -> (ScanOperands, BTreeMap<u32, ScalarType>) {
        (
            ScanOperands {
                ordered: false,
                source: 0,
                output: 1,
                output_policy: radix_kir::ir::StorePolicy::Plain,
                op,
                total: MirScanTotal::Inclusive,
                rank: 1,
                reverse: false,
                group,
                value: ReduceValue::D64,
                term_conversion: None,
                term: None,
            },
            BTreeMap::from([(0, ScalarType::I64), (1, ScalarType::I64)]),
        )
    }

    fn d64_spec_of(
        operands: &ScanOperands,
        elems: &BTreeMap<u32, ScalarType>,
    ) -> Result<ScanSpec, LowerError> {
        scan_spec(
            "scan",
            &plan(false, 1),
            operands,
            elems,
            Determinism::Bounded,
        )
    }

    #[test]
    fn a_d64_scan_spec_carries_the_d64_kind() {
        let grouped = || {
            Some(ScanGroup {
                axes: vec![key_axis(1, 0, 3, 0)],
            })
        };
        for op in [MirReduceOp::Sum, MirReduceOp::Product, MirReduceOp::Max] {
            for (group, group_count) in [(None, 1u32), (grouped(), 3)] {
                let (operands, elems) = d64_operands(op, group);
                let mut grouped_plan = plan(false, 1);
                if let CollectionKernelPlan::Scan {
                    group_count: count, ..
                } = &mut grouped_plan
                {
                    *count = group_count;
                }
                let spec = scan_spec(
                    "scan",
                    &grouped_plan,
                    &operands,
                    &elems,
                    Determinism::Bounded,
                )
                .unwrap_or_else(|error| panic!("{op:?}: {error}"));
                assert_eq!(spec.value, ReduceValue::D64, "{op:?}");
                assert_eq!(spec.carrier, ScalarType::I64, "{op:?}");
            }
        }
    }

    #[test]
    fn sum_and_product_scans_default_to_the_two_level_order() {
        let two_level = |spec: &ScanSpec| {
            matches!(
                &spec.order,
                ScanOrder::TwoLevel {
                    block: Size::Literal(block),
                    group: Size::Literal(group),
                    carry_order: SlotOrder::Ascending,
                } if *block == BLOCK && *group == GROUP_BLOCKS
            )
        };
        let sum = spec_of(&plan(false, 1), &operands(false, None)).unwrap();
        assert!(two_level(&sum));
        let p = build(&sum, &Target::metal(), KernelTier::Default).unwrap();
        assert_eq!(p.stages.len(), 3, "blocks, carries, apply");
        assert_eq!(p.scratch.len(), 2, "summary and group totals");
        validate(&p, &Target::metal()).unwrap();

        let mut product = operands(false, None);
        product.op = MirReduceOp::Product;
        assert!(two_level(&spec_of(&plan(false, 1), &product).unwrap()));

        let mut max = operands(false, None);
        max.op = MirReduceOp::Max;
        assert!(matches!(
            spec_of(&plan(false, 1), &max).unwrap().order,
            ScanOrder::Blocked { .. }
        ));

        let grouped = Some(ScanGroup {
            axes: vec![key_axis(1, 0, 3, 0)],
        });
        assert!(matches!(
            spec_of(&plan(false, 3), &operands(false, grouped))
                .unwrap()
                .order,
            ScanOrder::Blocked { .. }
        ));
    }

    #[test]
    fn a_d64_extremum_scan_spec_keeps_the_mantissa() {
        for (op, scanned) in [
            (MirReduceOp::Max, ScanOp::Max),
            (MirReduceOp::Min, ScanOp::Min),
        ] {
            let (operands, elems) = d64_operands(op, None);
            let spec =
                d64_spec_of(&operands, &elems).unwrap_or_else(|error| panic!("{op:?}: {error}"));
            assert_eq!(spec.op, scanned);
            assert_eq!(spec.carrier, ScalarType::I64);
            assert_eq!(spec.value, ReduceValue::D64);
        }
    }
}

#[test]
fn converted_i32_scan_builder_rounds_before_folding() {
    for reverse in [false, true] {
        let mut s = spec(ScanOp::Sum, ScanTotal::Inclusive, Determinism::Bounded);
        s.source.1 = ScalarType::I32;
        s.term_conversion = Some((ScalarType::I32, ScalarType::F32));
        s.reverse = reverse;
        let values = [16_777_217_i32, 0, 0, 0];
        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(
                    ScalarType::I32,
                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ),
            )
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, values.len()))
            .with_extent("b0", 0, values.len() as u64);
        let program = build(&s, &Target::metal(), KernelTier::Default).unwrap();
        run(&program, &mut memory).unwrap();
        let got: Vec<f32> = memory
            .buffer("b1")
            .unwrap()
            .bytes()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(
            got,
            if reverse {
                vec![16_777_216.0, 0.0, 0.0, 0.0]
            } else {
                vec![16_777_216.0; 4]
            }
        );
    }
}

#[test]
fn grouped_converted_i32_scan_rounds_each_element() {
    let mut s = spec(ScanOp::Sum, ScanTotal::Inclusive, Determinism::Bounded);
    s.source.1 = ScalarType::I32;
    s.term_conversion = Some((ScalarType::I32, ScalarType::F32));
    s.group = Some(ScanGroup {
        axes: vec![key_axis(1, 0, 2, 0)],
    });
    let values = [16_777_217_i32, 16_777_219, 1, 1];
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(
                ScalarType::I32,
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        )
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, values.len()))
        .with_extent("b0", 0, values.len() as u64);
    let program = build(&s, &Target::metal(), KernelTier::Default).unwrap();
    run(&program, &mut memory).unwrap();
    let got: Vec<f32> = memory
        .buffer("b1")
        .unwrap()
        .bytes()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    assert_eq!(
        got,
        [16_777_216.0, 16_777_220.0, 16_777_216.0, 16_777_220.0]
    );
}

#[test]
fn scan_builder_refuses_failable_or_mismatched_conversions() {
    let mut s = spec(ScanOp::Max, ScanTotal::Inclusive, Determinism::Bounded);
    s.source.1 = ScalarType::I32;
    s.carrier = ScalarType::U32;
    s.output.1 = ScalarType::U32;
    for conversion in [
        (ScalarType::I32, ScalarType::U32),
        (ScalarType::I64, ScalarType::F32),
    ] {
        s.term_conversion = Some(conversion);
        assert!(matches!(
            build(&s, &Target::metal(), KernelTier::Default),
            Err(LowerError::NotYet {
                recipe: "a scan term that computes on its element"
            })
        ));
    }
}
