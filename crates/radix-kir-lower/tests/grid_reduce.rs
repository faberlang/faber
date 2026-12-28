//! Grid reduce through KIR (design unit 7): build, validate, and run
//! against the independent oracle and the reference order.
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "test arithmetic over small shapes; exact compares are intended"
)]

use radix_kir::build::ProgramBuilder;
use radix_kir::fold::defined_grid_fold;
use radix_kir::{
    Determinism, FAULT_FATAL_BOUNDS, FoldOp, KernelTier, Program, ScalarType, Size, StageSpan,
    Stmt, Target, validate,
};
use radix_kir_lower::RefusalClass;
use radix_kir_lower::grid_reduce::{
    ArgCoords, GRID_FOLD_PARTIALS, GridCombine, GridReduceSpec, OutIndex, build, build_into, slots,
};
use radix_kir_oracle::{Buffer, Memory, Value, run};

fn spec(op: FoldOp, determinism: Determinism, combine: GridCombine) -> GridReduceSpec {
    GridReduceSpec {
        virtual_domain: None,
        ordered: false,
        name: "grid".into(),
        op,
        elem: ScalarType::F32,
        value: radix_kir_lower::lane::ReduceValue::Number,
        term: None,
        group: None,
        group_captures: Vec::new(),
        group_empty: None,
        input: "x".into(),
        output: "out".into(),
        output_elem: ScalarType::F32,
        output_policy: radix_kir::ir::StorePolicy::Plain,
        out_index: radix_kir_lower::grid_reduce::OutIndex::Const(1),
        arg_coords: ArgCoords::Flat,
        count: Size::Mul(
            Box::new(Size::extent("x", 0)),
            Box::new(Size::extent("x", 1)),
        ),
        determinism,
        combine,
    }
}

fn has_bounds_fault(block: &[Stmt]) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::Fault(record) => record.code == FAULT_FATAL_BOUNDS,
        Stmt::If {
            then_block,
            else_block,
            ..
        } => has_bounds_fault(then_block) || has_bounds_fault(else_block),
        Stmt::For { body, .. } | Stmt::Loop { body } => has_bounds_fault(body),
        _ => false,
    })
}

fn data(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
            (unit * 2.0 - 1.0) * scale
        })
        .collect()
}

#[test]
fn reduction_can_append_to_program_with_compute_typed_scratch_destination() {
    let target = Target::metal();
    let mut reduction = spec(FoldOp::Sum, Determinism::Bounded, GridCombine::TwoStage);
    reduction.elem = ScalarType::I32;
    reduction.output_elem = ScalarType::I8;
    reduction.output_policy = radix_kir::ir::StorePolicy::Saturating;
    reduction.out_index = OutIndex::Scratch;

    let mut builder = ProgramBuilder::new("composed", &target, KernelTier::Default);
    build_into(&reduction, &mut builder, &target).expect("appends reduction stages");
    let program = builder.build();

    assert_eq!(program.stages.len(), 2);
    assert_eq!(program.scratch.len(), 2);
    let reduced = program
        .scratch
        .iter()
        .find(|scratch| scratch.name == "grid_reduced")
        .expect("one-cell reduction result scratch");
    assert_eq!(reduced.elem, radix_kir::Type::Scalar(ScalarType::I64));
    assert_eq!(reduced.len, Size::lit(1));
    assert_eq!(reduced.init, radix_kir::ScratchInit::Undefined);
    assert!(program.stages.iter().all(|stage| {
        !stage
            .params()
            .iter()
            .any(|param| matches!(param, radix_kir::Param::Buffer { name, .. } if name == "out"))
    }));
    assert!(program.stages.iter().any(|stage| {
        stage
            .kernel()
            .expect("kernel stage")
            .scratch_names()
            .contains(&"grid_reduced".to_owned())
    }));
    validate(&program, &target).expect("valid composed reduction");
}

#[test]
fn scratch_destination_keeps_existing_last_workgroup_target_guard() {
    let mut reduction = spec(
        FoldOp::Sum,
        Determinism::Bounded,
        GridCombine::LastWorkgroup,
    );
    reduction.out_index = OutIndex::Scratch;
    let metal = Target::metal();
    let program = build(&reduction, &metal, KernelTier::Default).expect("Metal takes the form");
    assert_eq!(program.stages.len(), 1);
    assert!(
        program
            .scratch
            .iter()
            .any(|scratch| scratch.name == "grid_reduced")
    );
    validate(&program, &metal).expect("valid single-pass scratch reduction");

    let cpu = Target::cranelift();
    let error = build(&reduction, &cpu, KernelTier::Default).expect_err("CPU keeps two stages");
    assert!(matches!(
        error,
        radix_kir_lower::LowerError::Shape {
            reason: "the single-pass grid reduction on the CPU (it keeps the two stages)",
            class: RefusalClass::Impossible,
        }
    ));
}

/// A source of `rows x cols` values and a four-element destination.
fn memory(values: &[f32], rows: u64, cols: u64) -> Memory {
    assert_eq!(values.len() as u64, rows * cols);
    Memory::new()
        .with_buffer("x", Buffer::from_f32(values))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 4))
        .with_extent("x", 0, rows)
        .with_extent("x", 1, cols)
}

/// The shapes: single element, partial and exact blocks, several blocks per
/// slot, and more blocks than the slot cap.
const SHAPES: [(u64, u64); 6] = [(1, 1), (1, 255), (1, 256), (3, 87), (7, 143), (130, 3)];

/// A target whose slot cap is small, so a short source has several blocks per
/// slot (the cap is what bounds the real target at 1,024 slots).
fn capped() -> Target {
    let mut target = Target::metal();
    target.fill.grid_partial_cap = 2;
    target
}

const OPS: [FoldOp; 4] = [FoldOp::Sum, FoldOp::Product, FoldOp::Max, FoldOp::Min];

fn values_for(op: FoldOp, n: usize) -> Vec<f32> {
    match op {
        // Near one so a long product stays finite.
        FoldOp::Product => data(7, n, 0.001).into_iter().map(|v| 1.0 + v).collect(),
        _ => data(5, n, 4.0),
    }
}

fn program(op: FoldOp, determinism: Determinism, target: &Target) -> Program {
    build(
        &spec(op, determinism, GridCombine::TwoStage),
        target,
        KernelTier::Default,
    )
    .expect("builds")
}

fn out_of(memory: &Memory) -> f32 {
    memory.buffer("out").unwrap().f32s()[1]
}

#[test]
fn the_oracle_computes_the_whole_grid_reference_order_bit_for_bit() {
    let target = Target::metal();
    for op in OPS {
        let p = program(op, Determinism::Deterministic, &target);
        for (rows, cols) in SHAPES {
            let n = usize::try_from(rows * cols).unwrap();
            let values = values_for(op, n);
            let mut m = memory(&values, rows, cols);
            run(&p, &mut m).unwrap_or_else(|e| panic!("{op:?} {rows}x{cols}: {e}"));
            let w = slots(
                &spec(op, Determinism::Bounded, GridCombine::TwoStage).count,
                &target,
            )
            .eval(
                &radix_kir::NamedExtents::new()
                    .with("x", 0, rows)
                    .with("x", 1, cols),
            )
            .unwrap();
            let want =
                defined_grid_fold(op, &values, GRID_FOLD_PARTIALS, u32::try_from(w).unwrap())
                    .unwrap();
            assert_eq!(
                out_of(&m).to_bits(),
                want.to_bits(),
                "{op:?} {rows}x{cols}, {w} slots"
            );
        }
    }
}

/// A source of `values` boolean cells and a four-element destination.
fn boolean_memory(values: &[bool]) -> Memory {
    Memory::new()
        .with_buffer(
            "x",
            Buffer::from_bytes(
                ScalarType::Bool,
                values.iter().map(|value| u8::from(*value)).collect(),
            ),
        )
        .with_buffer("out", Buffer::zeroed(ScalarType::Bool, 4))
        .with_extent("x", 0, 1)
        .with_extent("x", 1, values.len() as u64)
}

fn out_bool(memory: &Memory) -> bool {
    match memory.buffer("out").unwrap().read(1).unwrap() {
        Value::Bool(flag) => flag,
        other => panic!("out[1] is {other:?}, not a bool"),
    }
}

/// Eight 256-lane workgroups fold their boolean partials with the quantifier's
/// own law: one planted false decides `all` and one planted true decides
/// `any`, so a combine that dropped or wrongly joined a partial flips the
/// result. The two-stage combine builds and runs on the oracle; the single-pass
/// combine is refused by name (its boolean scratch and atomics are not
/// implemented), so no route can select it.
#[test]
fn boolean_quantifiers_combine_across_every_workgroup() {
    let target = Target::metal();
    let n = 2048usize;
    for (op, decisive, expect) in [
        (FoldOp::All, false, false),
        (FoldOp::All, true, true),
        (FoldOp::Any, true, true),
        (FoldOp::Any, false, false),
    ] {
        let mut values = vec![op == FoldOp::All; n];
        values[1000] = decisive;
        let mut spec = spec(op, Determinism::Bounded, GridCombine::TwoStage);
        spec.elem = ScalarType::Bool;
        spec.output_elem = ScalarType::Bool;
        let p = build(&spec, &target, KernelTier::Default)
            .unwrap_or_else(|error| panic!("{op:?}: {error}"));
        validate(&p, &target).unwrap_or_else(|error| panic!("{op:?}: {error:?}"));
        let mut m = boolean_memory(&values);
        run(&p, &mut m).unwrap_or_else(|error| panic!("{op:?}: {error}"));
        assert_eq!(out_bool(&m), expect, "{op:?}");

        let mut single = spec.clone();
        single.combine = GridCombine::LastWorkgroup;
        let error = build(&single, &target, KernelTier::Default)
            .expect_err("the single pass must stay refused for a quantifier")
            .to_string();
        assert!(error.contains("a single-pass grid all or any"), "{error}");
    }
}

/// A source length that is not a whole number of 256-cell slots leaves padded
/// positions in the last slot. Each padded position must contribute the
/// quantifier's own identity (true for `all`, false for `any`): one planted
/// decisive cell still decides, so a padding that folded a plain zero or one
/// flips the answer.
#[test]
fn boolean_quantifiers_fold_padded_slots_with_their_identity() {
    let target = Target::metal();
    for n in [1usize, 255, 256, 300, 1000, 2048, 2100] {
        for (op, base, decisive, expect) in [
            (FoldOp::All, true, false, false),
            (FoldOp::All, true, true, true),
            (FoldOp::Any, false, true, true),
            (FoldOp::Any, false, false, false),
        ] {
            let mut values = vec![base; n];
            values[n / 2] = decisive;
            let mut spec = spec(op, Determinism::Bounded, GridCombine::TwoStage);
            spec.elem = ScalarType::Bool;
            spec.output_elem = ScalarType::Bool;
            let p = build(&spec, &target, KernelTier::Default)
                .unwrap_or_else(|error| panic!("{op:?} n={n}: {error}"));
            validate(&p, &target).unwrap_or_else(|error| panic!("{op:?} n={n}: {error:?}"));
            let mut m = boolean_memory(&values);
            run(&p, &mut m).unwrap_or_else(|error| panic!("{op:?} n={n}: {error}"));
            assert_eq!(out_bool(&m), expect, "{op:?} n={n}");
        }
    }
}

#[test]
fn a_capped_slot_count_folds_several_blocks_per_slot() {
    let target = capped();
    for op in OPS {
        let p = build(
            &spec(op, Determinism::Deterministic, GridCombine::TwoStage),
            &target,
            KernelTier::Default,
        )
        .unwrap();
        for (rows, cols) in [(1, 1500), (7, 151), (3, 513)] {
            let n = usize::try_from(rows * cols).unwrap();
            let values = values_for(op, n);
            let mut m = memory(&values, rows, cols);
            run(&p, &mut m).unwrap();
            let want = defined_grid_fold(op, &values, GRID_FOLD_PARTIALS, 2).unwrap();
            assert_eq!(out_of(&m).to_bits(), want.to_bits(), "{op:?} {rows}x{cols}");
        }
    }
}

/// The CPU KIR program uses the reference runner's canonical float order: the
/// terms are cut into fixed 1,024-element blocks folded left to right, and the
/// block partials are folded left to right. A sequential fold over the same
/// values gives 0.0, so the expected sum pins the block order.
#[test]
fn the_cpu_float_sum_and_product_fold_canonical_blocks_left_to_right() {
    let target = Target::cranelift();
    let n = 2048usize;
    let mut values = vec![1.0f32; n];
    values[0] = 1.0e8;
    values[n - 1] = -1.0e8;
    let canonical = |op: FoldOp| {
        let identity = if op == FoldOp::Product { 1.0 } else { 0.0 };
        let combine = |a: f32, b: f32| {
            if op == FoldOp::Product { a * b } else { a + b }
        };
        let partials: Vec<f32> = values
            .chunks(1024)
            .map(|block| block.iter().copied().fold(identity, combine))
            .collect();
        partials.into_iter().fold(identity, combine)
    };
    for op in [FoldOp::Sum, FoldOp::Product] {
        let p = program(op, Determinism::Deterministic, &target);
        let mut m = memory(&values, 1, n as u64);
        run(&p, &mut m).unwrap_or_else(|e| panic!("{op:?}: {e}"));
        assert_eq!(
            out_of(&m).to_bits(),
            canonical(op).to_bits(),
            "{op:?} canonical block order"
        );
    }
}

/// The canonical order does not stop at the target's partial cap: every
/// 1,024-element block keeps its own partial, even when the cap is smaller than
/// the block count. Folding blocks two at a time (the capped order) would give
/// 2.0 here; the canonical left-to-right fold gives 1.0.
#[test]
fn the_cpu_float_canonical_order_has_one_slot_per_block_past_the_cap() {
    let mut target = Target::cranelift();
    target.fill.grid_partial_cap = 2;
    let n = 4096usize;
    let mut values = vec![0.0f32; n];
    values[0] = 1.0e8;
    values[1024] = 1.0;
    values[2048] = -1.0e8;
    values[3072] = 1.0;
    let canonical = values
        .chunks(1024)
        .map(|block| block.iter().copied().fold(0.0, |a, b| a + b))
        .fold(0.0, |a, b| a + b);
    assert_eq!(canonical, 1.0);
    let p = program(FoldOp::Sum, Determinism::Deterministic, &target);
    let mut m = memory(&values, 1, n as u64);
    run(&p, &mut m).unwrap();
    assert_eq!(out_of(&m).to_bits(), canonical.to_bits());
}

#[test]
fn the_extremum_follows_the_combine_law_with_nan() {
    let target = Target::metal();
    let n = 1300usize;
    for op in [FoldOp::Max, FoldOp::Min] {
        let p = program(op, Determinism::Bounded, &target);
        // A number beats NaN wherever the NaNs sit.
        let mut values = data(11, n, 3.0);
        for index in [0, 1, 255, 256, 1000, 1299] {
            values[index] = f32::NAN;
        }
        let mut m = memory(&values, 1, n as u64);
        run(&p, &mut m).unwrap();
        let want = values.iter().copied().filter(|v| !v.is_nan()).fold(
            if op == FoldOp::Max {
                f32::MIN
            } else {
                f32::MAX
            },
            |a, b| {
                if op == FoldOp::Max {
                    a.max(b)
                } else {
                    a.min(b)
                }
            },
        );
        assert_eq!(out_of(&m), want, "{op:?}");
        // All NaN is NaN.
        let mut m = memory(&vec![f32::NAN; n], 1, n as u64);
        run(&p, &mut m).unwrap();
        assert!(out_of(&m).is_nan(), "{op:?}");
        // A planted extremum is found at any position.
        for at in [0usize, 255, 256, 511, 512, 1299] {
            let mut values = data(13, n, 1.0);
            values[at] = if op == FoldOp::Max { 100.0 } else { -100.0 };
            let mut m = memory(&values, 1, n as u64);
            run(&p, &mut m).unwrap();
            assert_eq!(out_of(&m), values[at], "{op:?} at {at}");
        }
    }
}

#[test]
fn a_program_has_two_stages_sharing_one_partials_scratch() {
    let p = program(FoldOp::Sum, Determinism::Deterministic, &Target::metal());
    assert_eq!(p.stages.len(), 2);
    assert_eq!(p.scratch.len(), 1);
    assert_eq!(p.scratch[0].name, "partials");
    // The first stage carries the grid-stage fold data.
    let dump = radix_kir::dump::dump(&p);
    assert!(dump.contains("grid="), "{dump}");
    for stage in &p.stages {
        assert!(matches!(stage.span, StageSpan::First { .. }));
    }
}

#[test]
fn every_form_validates_on_every_target() {
    for target in gpu_targets() {
        for op in OPS {
            for determinism in [Determinism::Bounded, Determinism::Deterministic] {
                let p = program(op, determinism, &target);
                validate(&p, &target).unwrap_or_else(|e| panic!("{op:?} {determinism:?}: {e:?}"));
                assert_eq!(p.stages.len(), 2);
                assert_eq!(p.scratch.len(), 1);
            }
            // The single pass: one stage, a partials scratch and a ticket.
            let p = build(
                &spec(op, Determinism::Bounded, GridCombine::LastWorkgroup),
                &target,
                KernelTier::Default,
            )
            .unwrap();
            validate(&p, &target).unwrap_or_else(|e| panic!("{op:?} single pass: {e:?}"));
            assert_eq!(p.stages.len(), 1);
            assert_eq!(p.scratch.len(), 2);
        }
        // The `d64` sum: two word partials scratches over two stages.
        let p = build(&d64_sum_spec(), &target, KernelTier::Default).unwrap();
        validate(&p, &target).unwrap_or_else(|e| panic!("d64 sum: {e:?}"));
        assert_eq!(p.stages.len(), 2);
        assert_eq!(p.scratch.len(), 2);
    }
}

fn gpu_targets() -> [Target; 3] {
    [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ]
}

#[test]
fn forms_the_builder_does_not_take_are_refused_by_name() {
    let target = Target::metal();
    let mut s = spec(FoldOp::Sum, Determinism::Bounded, GridCombine::TwoStage);
    s.elem = ScalarType::Bool;
    let error = build(&s, &target, KernelTier::Default)
        .unwrap_err()
        .to_string();
    // A numeric fold over booleans stays refused now that the boolean folds
    // exist: only `all` and `any` may fold a boolean value.
    assert!(
        error.contains("a grid boolean fold with a non-boolean value"),
        "{error}"
    );
    // A fold still stays in its number family: a storage-only float has no
    // fold type at all.
    s.elem = ScalarType::F16;
    let error = build(&s, &target, KernelTier::Default)
        .unwrap_err()
        .to_string();
    assert!(error.contains("not floats or integers"), "{error}");
    // A fold stays in its number family: an integer fold lands in an integer cell.
    s.elem = ScalarType::I32;
    let error = build(&s, &target, KernelTier::Default)
        .unwrap_err()
        .to_string();
    assert!(error.contains("non-integer cell"), "{error}");
    s.elem = ScalarType::F32;
    s.output_elem = ScalarType::I32;
    let error = build(&s, &target, KernelTier::Default)
        .unwrap_err()
        .to_string();
    assert!(error.contains("non-float cell"), "{error}");
    // An arg reduction over integers builds too: its elements widen to the
    // fold type and its winner is the lowest source index.
    let mut s = arg_spec(FoldOp::ArgMax, GridCombine::TwoStage);
    s.elem = ScalarType::I32;
    build(&s, &target, KernelTier::Default).expect("an integer arg reduction builds");
    let s = spec(FoldOp::Mean, Determinism::Bounded, GridCombine::TwoStage);
    let error = build(&s, &target, KernelTier::Default)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("sum, product, max, min, argmax or argmin"),
        "{error}"
    );
    // An arg reduction's result is an index: it is stored to an integer cell.
    let s = spec(FoldOp::ArgMax, Determinism::Bounded, GridCombine::TwoStage);
    let error = build(&s, &target, KernelTier::Default)
        .unwrap_err()
        .to_string();
    assert!(error.contains("non-integer cell"), "{error}");
    let s = spec(
        FoldOp::Sum,
        Determinism::Deterministic,
        GridCombine::LastWorkgroup,
    );
    let error = build(&s, &target, KernelTier::Default)
        .unwrap_err()
        .to_string();
    assert!(error.contains("deterministic"), "{error}");
}

// ---- integer elements --------------------------------------------------------

/// A reduction of `elem` integers stored to a cell of `output` by `policy`.
fn int_spec(
    op: FoldOp,
    elem: ScalarType,
    output: ScalarType,
    policy: radix_kir::ir::StorePolicy,
) -> GridReduceSpec {
    let mut s = spec(op, Determinism::Deterministic, GridCombine::TwoStage);
    s.elem = elem;
    s.output_elem = output;
    s.output_policy = policy;
    s
}

/// `n` pseudo-random integers in `-range ..= range` (`0 ..= range` when
/// `signed` is false).
fn ints(seed: u64, n: usize, range: i64, signed: bool) -> Vec<i64> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let span = u64::try_from(range).unwrap() * if signed { 2 } else { 1 } + 1;
            let draw = i64::try_from(state % span).unwrap();
            if signed { draw - range } else { draw }
        })
        .collect()
}

fn int_buffer(elem: ScalarType, values: &[i64]) -> Buffer {
    let width = elem.size_bytes() as usize;
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes()[..width].to_vec())
        .collect();
    Buffer::from_bytes(elem, bytes)
}

/// Cell `index` of an integer buffer, as the exact integer it holds.
fn int_cell(buffer: &Buffer, index: usize) -> i128 {
    let elem = buffer.elem();
    let width = elem.size_bytes() as usize;
    let mut word = [0u8; 8];
    word[..width].copy_from_slice(&buffer.bytes()[index * width..(index + 1) * width]);
    let raw = u64::from_le_bytes(word);
    let signed = matches!(
        elem,
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64
    );
    if signed {
        let bits = width * 8;
        i128::from((raw << (64 - bits)) as i64 >> (64 - bits))
    } else {
        i128::from(raw)
    }
}

fn int_memory(
    elem: ScalarType,
    output: ScalarType,
    values: &[i64],
    rows: u64,
    cols: u64,
) -> Memory {
    assert_eq!(values.len() as u64, rows * cols);
    Memory::new()
        .with_buffer("x", int_buffer(elem, values))
        .with_buffer("out", Buffer::zeroed(output, 4))
        .with_extent("x", 0, rows)
        .with_extent("x", 1, cols)
}

fn int_reference(op: FoldOp, values: &[i64]) -> i128 {
    match op {
        FoldOp::Sum => values.iter().map(|v| i128::from(*v)).sum(),
        FoldOp::Product => values.iter().map(|v| i128::from(*v)).product(),
        FoldOp::Max => values.iter().map(|v| i128::from(*v)).max().unwrap(),
        FoldOp::Min => values.iter().map(|v| i128::from(*v)).min().unwrap(),
        other => panic!("{other:?}"),
    }
}

/// Values a product of every length keeps small: ones, a few twos and, when
/// `signed`, minus ones.
fn factors(n: usize, signed: bool) -> Vec<i64> {
    (0..n)
        .map(|i| match i % 41 {
            7 => 2,
            13 | 29 if signed => -1,
            _ => 1,
        })
        .collect()
}

/// The fold of integers is exact whatever the slots, partials and blocks it
/// is cut into: every operation, signed and unsigned, narrow and wide, with
/// the real slot count and a capped one (several blocks per slot).
#[test]
fn an_integer_reduction_is_the_exact_value_whatever_the_slots() {
    use radix_kir::ir::StorePolicy::Trapping;
    // A few shapes per kind: the oracle runs every lane of every workgroup.
    let shapes = [(1, 1), (1, 256), (3, 87), (7, 143)];
    for (target, elem, output, signed) in [
        (Target::metal(), ScalarType::I32, ScalarType::I64, true),
        (capped(), ScalarType::U32, ScalarType::U64, false),
        (capped(), ScalarType::I64, ScalarType::I64, true),
        (Target::metal(), ScalarType::U8, ScalarType::U32, false),
    ] {
        for op in OPS {
            let p = build(
                &int_spec(op, elem, output, Trapping),
                &target,
                KernelTier::Default,
            )
            .expect("builds");
            validate(&p, &target).unwrap_or_else(|e| panic!("{elem:?} {op:?}: {e:?}"));
            for (rows, cols) in shapes {
                let n = usize::try_from(rows * cols).unwrap();
                let values = if op == FoldOp::Product {
                    factors(n, signed)
                } else if elem == ScalarType::U8 {
                    ints(11, n, 255, false)
                } else {
                    ints(11, n, 90, signed)
                };
                let mut m = int_memory(elem, output, &values, rows, cols);
                run(&p, &mut m).unwrap_or_else(|e| panic!("{elem:?} {op:?} {rows}x{cols}: {e}"));
                assert_eq!(
                    int_cell(m.buffer("out").unwrap(), 1),
                    int_reference(op, &values),
                    "{elem:?} {op:?} {rows}x{cols}"
                );
            }
        }
    }
}

/// The elements an integer arg reduction is tested over: every integer cell
/// type, narrow and wide, signed and unsigned.
const INT_ELEMS: [ScalarType; 8] = [
    ScalarType::I8,
    ScalarType::I16,
    ScalarType::I32,
    ScalarType::I64,
    ScalarType::U8,
    ScalarType::U16,
    ScalarType::U32,
    ScalarType::U64,
];

/// An arg reduction of `elem` integers stored to a cell of `output`.
fn int_arg_spec(op: FoldOp, elem: ScalarType, output: ScalarType) -> GridReduceSpec {
    let mut s = arg_spec(op, GridCombine::TwoStage);
    s.elem = elem;
    s.output_elem = output;
    s
}

fn int_arg_memory(elem: ScalarType, values: &[i64], rows: u64, cols: u64) -> Memory {
    int_memory(elem, ScalarType::U32, values, rows, cols)
}

/// The least and greatest value `elem` holds, as the `i64` whose low bytes are
/// the element's (so a `u64::MAX` is passed as `-1`).
fn int_extremes(elem: ScalarType) -> (i64, i64) {
    match elem {
        ScalarType::I8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
        ScalarType::I16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
        ScalarType::I32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
        ScalarType::I64 => (i64::MIN, i64::MAX),
        ScalarType::U8 => (0, i64::from(u8::MAX)),
        ScalarType::U16 => (0, i64::from(u16::MAX)),
        ScalarType::U32 => (0, i64::from(u32::MAX)),
        ScalarType::U64 => (0, -1),
        other => panic!("{other:?} is not an integer element"),
    }
}

/// The first index of `op`'s extremum over the cells of `buffer`: an
/// independent reference, read from the same bytes the oracle reads.
fn int_arg_reference(op: FoldOp, buffer: &Buffer) -> i128 {
    let count = buffer.bytes().len() / buffer.elem().size_bytes() as usize;
    let mut best = 0;
    for index in 1..count {
        let value = int_cell(buffer, index);
        let current = int_cell(buffer, best);
        let better = if op == FoldOp::ArgMax {
            value > current
        } else {
            value < current
        };
        if better {
            best = index;
        }
    }
    i128::try_from(best).unwrap()
}

/// Sources of an integer arg reduction: heavily tied small values, the
/// extremum planted at index zero and on strides that cross slot boundaries,
/// the type's own extremes, and sources that are entirely one value (a seen
/// element equal to the identity still beats the unseen index).
fn int_arg_inputs(op: FoldOp, elem: ScalarType, n: usize) -> Vec<Vec<i64>> {
    let signed = matches!(
        elem,
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64
    );
    let (low, high) = int_extremes(elem);
    let extreme = if op == FoldOp::ArgMax { high } else { low };
    let mut inputs = vec![ints(21, n, 2, signed)];
    for stride in [1, (n / 4).max(1), (n / 3).max(1), (n / 2).max(1)] {
        let mut values = ints(23, n, 2, signed);
        for at in (0..n).step_by(stride) {
            values[at] = extreme;
        }
        inputs.push(values);
    }
    let mut mixed: Vec<i64> = (0..n)
        .map(|i| if i % 2 == 0 { low } else { high })
        .collect();
    mixed[n - 1] = extreme;
    inputs.push(mixed);
    inputs.push(vec![low; n]);
    inputs.push(vec![high; n]);
    inputs
}

/// An integer argmax or argmin is the lowest source index of its extremum,
/// over every integer element type, the real and a capped slot count, tied
/// data, the type extremes and the identity itself.
#[test]
fn an_integer_arg_reduction_is_the_lowest_index_of_the_extremum() {
    let mut three = Target::metal();
    three.fill.grid_partial_cap = 3;
    for target in [Target::metal(), capped(), three] {
        for elem in INT_ELEMS {
            for op in ARGS {
                // The oracle models no fences or atomics, so the single pass is
                // run on Metal (`integer_arg_reduce_on_metal_matches_the_oracle_exactly`).
                let p = build(
                    &int_arg_spec(op, elem, ScalarType::U32),
                    &target,
                    KernelTier::Default,
                )
                .unwrap_or_else(|e| panic!("{elem:?} {op:?}: {e:?}"));
                validate(&p, &target).unwrap_or_else(|e| panic!("{elem:?} {op:?}: {e:?}"));
                for (rows, cols) in SHAPES {
                    let n = usize::try_from(rows * cols).unwrap();
                    for values in int_arg_inputs(op, elem, n) {
                        let mut m = int_arg_memory(elem, &values, rows, cols);
                        run(&p, &mut m)
                            .unwrap_or_else(|e| panic!("{elem:?} {op:?} {rows}x{cols}: {e}"));
                        assert_eq!(
                            int_cell(m.buffer("out").unwrap(), 1),
                            int_arg_reference(op, &int_buffer(elem, &values)),
                            "{elem:?} {op:?} {rows}x{cols} cap {}",
                            target.fill.grid_partial_cap
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn an_integer_arg_reduction_validates_and_prints_on_metal() {
    for elem in [
        ScalarType::I8,
        ScalarType::U16,
        ScalarType::I32,
        ScalarType::U64,
    ] {
        for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
            for op in ARGS {
                let mut s = int_arg_spec(op, elem, ScalarType::U32);
                s.combine = combine;
                let target = Target::metal();
                let p = build(&s, &target, KernelTier::Default)
                    .unwrap_or_else(|e| panic!("{elem:?} {op:?} {combine:?}: {e:?}"));
                validate(&p, &target)
                    .unwrap_or_else(|e| panic!("{elem:?} {op:?} {combine:?}: {e:?}"));
            }
        }
    }
}

/// An integer arg reduction validates on every target, in both
/// combines.
#[test]
fn an_integer_arg_reduction_validates_on_every_target() {
    for target in gpu_targets() {
        for elem in [
            ScalarType::I8,
            ScalarType::U16,
            ScalarType::I32,
            ScalarType::U64,
        ] {
            for output in [ScalarType::I32, ScalarType::U32] {
                for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
                    for op in ARGS {
                        let mut s = int_arg_spec(op, elem, output);
                        s.combine = combine;
                        let p = build(&s, &target, KernelTier::Default)
                            .unwrap_or_else(|e| panic!("{elem:?} {op:?} {combine:?}: {e:?}"));
                        validate(&p, &target)
                            .unwrap_or_else(|e| panic!("{elem:?} {op:?} {combine:?}: {e:?}"));
                    }
                }
            }
        }
    }
}

/// A `d64` sum folds the `i64` mantissa as two words: an `i64` sum of the
/// high word and a `u64` sum of the low word, recombined by lane 0.
fn d64_sum_spec() -> GridReduceSpec {
    let mut s = int_spec(
        FoldOp::Sum,
        ScalarType::I64,
        ScalarType::I64,
        radix_kir::ir::StorePolicy::Plain,
    );
    s.value = radix_kir_lower::lane::ReduceValue::D64;
    s
}

/// The six permutations of three elements.
const ORDERS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// A `d64` total that leaves the `i64` range part way through is exact
/// whatever the order: the two word partials cancel before the lane-0
/// recombination.
#[test]
fn a_d64_sum_cancels_exactly_in_every_order() {
    let target = Target::metal();
    let p = build(&d64_sum_spec(), &target, KernelTier::Default).expect("builds");
    validate(&p, &target).expect("a valid d64 sum");
    for carriers in [
        [i64::MAX, 1, -i64::MAX],
        [i64::MIN, -1, i64::MAX],
        [i64::MAX, i64::MAX, -i64::MAX],
        [-i64::MAX, -i64::MAX, i64::MAX],
    ] {
        for order in ORDERS {
            let values: Vec<i64> = order.iter().map(|i| carriers[*i]).collect();
            let mut m = int_memory(ScalarType::I64, ScalarType::I64, &values, 1, 3);
            run(&p, &mut m).unwrap_or_else(|e| panic!("{carriers:?} {order:?}: {e}"));
            assert_eq!(
                int_cell(m.buffer("out").unwrap(), 1),
                int_reference(FoldOp::Sum, &values),
                "{carriers:?} {order:?}"
            );
        }
    }
}

/// A long `d64` sum keeps the fractional carriers' low words: 5 x 1,025
/// cycled values total 1,025 x 100,000,002, over several slots under a small
/// cap as well as at the real one.
#[test]
fn a_d64_sum_holds_across_many_terms_and_several_slots() {
    let values: Vec<i64> = [i64::MAX, 1, -i64::MAX, 125_000_001, -25_000_000]
        .into_iter()
        .cycle()
        .take(5 * 1025)
        .collect();
    let want = 1025 * 100_000_002;
    for target in [Target::metal(), capped()] {
        let p = build(&d64_sum_spec(), &target, KernelTier::Default).expect("builds");
        validate(&p, &target).expect("a valid d64 sum");
        let mut m = int_memory(ScalarType::I64, ScalarType::I64, &values, 5, 1025);
        run(&p, &mut m).unwrap_or_else(|e| panic!("{}: {e}", target.id));
        assert_eq!(int_cell(m.buffer("out").unwrap(), 1), want, "{}", target.id);
    }
}

/// A total that does not fit the `d64` cell faults in the lane-0 epilogue
/// instead of storing; so does a scratch destination.
#[test]
fn a_d64_sum_outside_the_cell_faults() {
    let mut scratch = d64_sum_spec();
    scratch.out_index = OutIndex::Scratch;
    let target = Target::metal();
    let p = build(&d64_sum_spec(), &target, KernelTier::Default).expect("builds");
    let scratch_program = build(&scratch, &target, KernelTier::Default).expect("builds");
    validate(&scratch_program, &target).expect("a valid scratch d64 sum");
    for carriers in [[i64::MAX, 1], [i64::MIN, -1]] {
        for program in [&p, &scratch_program] {
            let mut m = int_memory(ScalarType::I64, ScalarType::I64, &carriers, 1, 2);
            let execution = run(program, &mut m).unwrap();
            assert!(
                matches!(
                    execution.fault,
                    Some(radix_kir_oracle::FaultReport {
                        kind: radix_kir_oracle::FaultKind::Explicit {
                            code: radix_kir::FAULT_FATAL_ARITHMETIC,
                            ..
                        },
                        ..
                    })
                ),
                "{carriers:?}: {execution:?}"
            );
        }
    }
}

/// The neighbouring forms keep their own answers: a `d64` maximum is the
/// mantissa extremum, and the `d64` forms without an exact fold keep their
/// refusals by name.
#[test]
fn d64_forms_outside_the_exact_sum_are_refused_by_name() {
    let target = Target::metal();
    let mut maximum = d64_sum_spec();
    maximum.op = FoldOp::Max;
    let p = build(&maximum, &target, KernelTier::Default).expect("a d64 maximum builds");
    validate(&p, &target).expect("a valid d64 maximum");
    let mut m = int_memory(ScalarType::I64, ScalarType::I64, &[-5, 7, 3], 1, 3);
    run(&p, &mut m).expect("a d64 maximum runs");
    assert_eq!(int_cell(m.buffer("out").unwrap(), 1), 7);

    let mut product = d64_sum_spec();
    product.op = FoldOp::Product;
    let error = build(&product, &target, KernelTier::Default)
        .unwrap_err()
        .to_string();
    assert!(error.contains("grid product over d64"), "{error}");

    let mut single = d64_sum_spec();
    single.combine = GridCombine::LastWorkgroup;
    let error = build(&single, &target, KernelTier::Default)
        .unwrap_err()
        .to_string();
    assert!(error.contains("single-pass grid sum over d64"), "{error}");
}

/// The cell's policy decides what a value outside its width becomes: the fold
/// itself is exact.
#[test]
fn an_integer_total_outside_the_cell_is_the_cells_policy() {
    use radix_kir::ir::StorePolicy::{Saturating, Trapping, Wrapping};
    let target = Target::metal();
    // Four elements of 2^30 sum to 2^32.
    let values = [1i64 << 30; 4];
    let result = |policy| {
        let p = build(
            &int_spec(FoldOp::Sum, ScalarType::I32, ScalarType::I32, policy),
            &target,
            KernelTier::Default,
        )
        .unwrap();
        let mut m = int_memory(ScalarType::I32, ScalarType::I32, &values, 1, 4);
        let execution = run(&p, &mut m).unwrap();
        (execution, int_cell(m.buffer("out").unwrap(), 1))
    };
    let (execution, _) = result(Trapping);
    assert!(
        matches!(
            execution.fault,
            Some(radix_kir_oracle::FaultReport {
                kind: radix_kir_oracle::FaultKind::Trap(
                    radix_kir::semantics::NumericError::OutOfRange { .. }
                ),
                ..
            })
        ),
        "{execution:?}"
    );
    let (execution, cell) = result(Wrapping);
    assert!(execution.fault.is_none(), "{execution:?}");
    assert_eq!(cell, 0);
    let (execution, cell) = result(Saturating);
    assert!(execution.fault.is_none(), "{execution:?}");
    assert_eq!(cell, i128::from(i32::MAX));
    // The same elements into a 64-bit cell are the exact total.
    let p = build(
        &int_spec(FoldOp::Sum, ScalarType::I32, ScalarType::I64, Trapping),
        &target,
        KernelTier::Default,
    )
    .unwrap();
    let mut m = int_memory(ScalarType::I32, ScalarType::I64, &values, 1, 4);
    assert!(run(&p, &mut m).unwrap().fault.is_none());
    assert_eq!(int_cell(m.buffer("out").unwrap(), 1), 1 << 32);
}

/// A grouped integer sum folds each bucket exactly.
#[test]
fn a_grouped_integer_reduction_sums_each_bucket_exactly() {
    use radix_kir::ir::StorePolicy::Trapping;
    let target = Target::metal();
    for groups in [1u64, 7] {
        let mut s = grouped_spec(FoldOp::Sum, groups, Determinism::Deterministic);
        s.elem = ScalarType::I32;
        s.output_elem = ScalarType::I64;
        s.output_policy = Trapping;
        let p = build(&s, &target, KernelTier::Default).unwrap();
        validate(&p, &target).unwrap();
        for n in [1usize, 63, 65, 1_000, 4_097] {
            let values = ints(3, n, 1_000_000, true);
            let mut m = Memory::new()
                .with_buffer("x", int_buffer(ScalarType::I32, &values))
                .with_buffer("out", Buffer::zeroed(ScalarType::I64, groups as usize))
                .with_extent("x", 0, n as u64);
            run(&p, &mut m).unwrap_or_else(|e| panic!("g={groups} n={n}: {e}"));
            for g in 0..groups as usize {
                let want: i128 = values
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i % groups as usize == g)
                    .map(|(_, v)| i128::from(*v))
                    .sum();
                assert_eq!(
                    int_cell(m.buffer("out").unwrap(), g),
                    want,
                    "g={groups} n={n} bucket {g}"
                );
            }
        }
    }
}

/// Integer folds validate and print on every target, in both determinisms and
/// the single pass.
#[test]
fn integer_reductions_validate_and_print_on_every_target() {
    use radix_kir::ir::StorePolicy::Trapping;
    for target in gpu_targets() {
        for (elem, output) in [
            (ScalarType::I32, ScalarType::I32),
            (ScalarType::U32, ScalarType::U32),
            (ScalarType::I64, ScalarType::I64),
            (ScalarType::U64, ScalarType::U64),
            (ScalarType::I8, ScalarType::I64),
        ] {
            for op in OPS {
                for (determinism, combine) in [
                    (Determinism::Bounded, GridCombine::TwoStage),
                    (Determinism::Deterministic, GridCombine::TwoStage),
                    (Determinism::Bounded, GridCombine::LastWorkgroup),
                ] {
                    let mut s = int_spec(op, elem, output, Trapping);
                    s.determinism = determinism;
                    s.combine = combine;
                    let p = build(&s, &target, KernelTier::Default).unwrap();
                    validate(&p, &target)
                        .unwrap_or_else(|e| panic!("{elem:?} {op:?} {combine:?}: {e:?}"));
                }
            }
        }
    }
}

#[test]
fn single_pass_broadcasts_the_flag_without_an_extra_fold_for_every_operation() {
    let target = Target::metal();
    for op in OPS {
        for combine in [GridCombine::LastWorkgroup, GridCombine::TwoStage] {
            let p = build(
                &spec(op, Determinism::Bounded, combine),
                &target,
                KernelTier::Default,
            )
            .unwrap();
            validate(&p, &target).unwrap();
            let body = &p.stages[0].kernel().unwrap().body;
            // The first stage needs one fold for its input, not a second fold
            // just to make the ticket flag uniform.
            assert_eq!(
                body.iter().filter(|s| matches!(s, Stmt::Fold(_))).count(),
                1,
                "{op:?}"
            );
            let broadcasts = body
                .iter()
                .filter(|s| format!("{s:?}").contains("WorkgroupBroadcast"))
                .count();
            assert_eq!(
                broadcasts,
                usize::from(matches!(combine, GridCombine::LastWorkgroup)),
                "{op:?}"
            );
        }
    }
}

/// The single pass's last-workgroup protocol (the memory model, per lane):
/// lane 0 reads the ticket and acquires before the barrier that publishes to
/// the other lanes, and only the workgroup that took the last ticket reads
/// `partials`, so no other workgroup races the stores still in flight.
#[test]
fn the_single_pass_acquires_before_the_barrier_and_only_the_last_workgroup_reads_partials() {
    use radix_kir::ir::{MemoryOrder, Stmt};
    let target = Target::metal();
    let p = build(
        &spec(
            FoldOp::Sum,
            Determinism::Bounded,
            GridCombine::LastWorkgroup,
        ),
        &target,
        KernelTier::Default,
    )
    .unwrap();
    let body = &p.stages[0].kernel().expect("kernel stage").body;
    let reads_partials = |stmt: &Stmt| {
        format!("{stmt:?}").contains("name: \"partials\"") && matches!(stmt, Stmt::Fold(_))
    };
    let barrier = body
        .iter()
        .position(|stmt| matches!(stmt, Stmt::Barrier))
        .expect("the ticket is published by a barrier");
    // The lane that read the ticket acquires before the barrier.
    let ticket_block = body[..barrier]
        .iter()
        .find_map(|stmt| match stmt {
            Stmt::If { then_block, .. }
                if then_block.iter().any(|s| matches!(s, Stmt::Atomic { .. })) =>
            {
                Some(then_block)
            }
            _ => None,
        })
        .expect("lane 0 takes the ticket before the barrier");
    let atomic = ticket_block
        .iter()
        .position(|s| matches!(s, Stmt::Atomic { .. }))
        .unwrap();
    assert!(
        ticket_block[atomic..].iter().any(|s| matches!(
            s,
            Stmt::Fence {
                order: MemoryOrder::Acquire,
                ..
            }
        )),
        "{ticket_block:?}"
    );
    // Each lane must acquire device memory after the workgroup barrier and
    // before entering the last-workgroup branch, not just the ticket lane.
    let combine = body[barrier + 1..]
        .iter()
        .position(|stmt| {
            matches!(
                stmt,
                Stmt::If { then_block, .. } if then_block.iter().any(reads_partials)
            )
        })
        .expect("last-workgroup branch");
    assert!(
        body[barrier + 1..barrier + 1 + combine]
            .iter()
            .any(|s| matches!(
                s,
                Stmt::Fence {
                    scope: radix_kir::ir::Scope::Device,
                    order: MemoryOrder::Acquire,
                }
            )),
        "every lane needs a device acquire before reading partials"
    );
    // The partials are folded only under the uniform last-workgroup branch.
    assert!(
        !body.iter().any(reads_partials),
        "a fold of the partials outside the last-workgroup branch"
    );
    assert!(
        body[barrier..].iter().any(|stmt| matches!(
            stmt,
            Stmt::If { then_block, .. } if then_block.iter().any(reads_partials)
        )),
        "{body:?}"
    );
    // The last-workgroup branch is guarded by a workgroup broadcast of lane
    // 0's flag, not by a workgroup fold of the shared value.
    let last_cond = body[barrier..]
        .iter()
        .find_map(|stmt| match stmt {
            Stmt::If {
                cond, then_block, ..
            } if then_block.iter().any(reads_partials) => Some(cond),
            _ => None,
        })
        .expect("last-workgroup branch condition");
    let cond = format!("{last_cond:?}");
    assert!(cond.contains("WorkgroupBroadcast"), "{cond}");
    assert!(!cond.contains("Fold"), "{cond}");
    use radix_kir::ir::{CompareOp, Constant, Expr, Place};
    let Expr::Compare(CompareOp::Eq, left, right) = last_cond else {
        panic!("expected a flag equality: {last_cond:?}");
    };
    assert!(matches!(
        right.as_ref(),
        Expr::Const(Constant::Int {
            ty: ScalarType::U32,
            value: 1
        })
    ));
    let Expr::WorkgroupBroadcast { value } = left.as_ref() else {
        panic!("expected the broadcast flag: {left:?}");
    };
    assert!(matches!(value.as_ref(), Expr::Load {
        from: Place::Shared { array, index }, ..
    } if array == "last" && matches!(index.as_ref(), Expr::Const(Constant::Int { ty: ScalarType::U32, value: 0 }))));
    validate(&p, &target).unwrap_or_else(|e| panic!("{e:?}"));
}

/// The single pass runs on the oracle too: the oracle executes a stage's
/// workgroups in launch order, so the ticket order is the launch order and the
/// last ticket is the last workgroup to finish. Its bits equal the two-stage
/// program's oracle bits, at shapes that need several slots (the last
/// workgroup is whichever takes the final ticket).
#[test]
fn the_single_pass_on_the_oracle_equals_the_two_stage_bits() {
    let target = Target::metal();
    for op in OPS {
        let one = build(
            &spec(op, Determinism::Bounded, GridCombine::LastWorkgroup),
            &target,
            KernelTier::Default,
        )
        .expect("Metal takes the single pass");
        let two = build(
            &spec(op, Determinism::Bounded, GridCombine::TwoStage),
            &target,
            KernelTier::Default,
        )
        .expect("the two stages build");
        for (rows, cols) in [(1, 1), (3, 87), (130, 3)] {
            let n = usize::try_from(rows * cols).unwrap();
            let inputs = memory(&values_for(op, n), rows, cols);
            let mut want = inputs.clone();
            run(&two, &mut want).unwrap_or_else(|e| panic!("two-stage {op:?} {rows}x{cols}: {e}"));
            let mut got = inputs.clone();
            run(&one, &mut got).unwrap_or_else(|e| panic!("single-pass {op:?} {rows}x{cols}: {e}"));
            assert_eq!(
                out_of(&got).to_bits(),
                out_of(&want).to_bits(),
                "{op:?} {rows}x{cols}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Computed terms and grouped reductions
// ---------------------------------------------------------------------------

use radix_kir::VarId;
use radix_kir::build::expr::{add, convert, lit_f32, lit_u64, lt, mul, rem};
use radix_kir_lower::grid_reduce::{TERM_VAR_BASE, TermCapture, TermStage};
use radix_kir_lower::scan::{BLOCK, KEY_VAR_BASE, KeyAxis, ScanGroup};

/// The term `element * 2 + row`: it reads the element and the first
/// coordinate of a rank-two source.
fn row_term() -> TermStage {
    let coords = vec![VarId(TERM_VAR_BASE), VarId(TERM_VAR_BASE + 1)];
    let element = VarId(TERM_VAR_BASE + 2);
    TermStage {
        value: add(
            mul(radix_kir::Expr::Var(element), lit_f32(2.0)),
            convert(radix_kir::Expr::Var(coords[0]), ScalarType::F32),
        ),
        coords,
        element,
        element_scalar: ScalarType::F32,
        element_lanes: 1,
        block: Vec::new(),
        value_scalar: ScalarType::F32,
        captures: Vec::new(),
    }
}

/// A computed term folds in the reference order. A term with no captures and
/// a float fold fuses into the fold's element: no `terms` scratch and no
/// stage ahead of it, only the partials and the combine.
#[test]
fn a_computed_term_folds_in_the_reference_order() {
    let target = Target::metal();
    for op in OPS {
        let mut s = spec(op, Determinism::Deterministic, GridCombine::TwoStage);
        s.term = Some(row_term());
        let p = build(&s, &target, KernelTier::Default).expect("builds");
        assert_eq!(p.stages.len(), 2, "the fused term has no terms stage");
        assert!(
            p.scratch.iter().all(|s| s.name != "terms"),
            "no terms scratch"
        );
        validate(&p, &target).unwrap_or_else(|e| panic!("{op:?}: {e:?}"));
        for (rows, cols) in SHAPES {
            let n = usize::try_from(rows * cols).unwrap();
            let values = values_for(op, n);
            let terms: Vec<f32> = values
                .iter()
                .enumerate()
                .map(|(i, v)| v * 2.0 + (i as u64 / cols) as f32)
                .collect();
            let mut m = memory(&values, rows, cols);
            run(&p, &mut m).unwrap_or_else(|e| panic!("{op:?} {rows}x{cols}: {e}"));
            let w = slots(&s.count, &target)
                .eval(
                    &radix_kir::NamedExtents::new()
                        .with("x", 0, rows)
                        .with("x", 1, cols),
                )
                .unwrap();
            let want = defined_grid_fold(op, &terms, GRID_FOLD_PARTIALS, u32::try_from(w).unwrap())
                .unwrap();
            assert_eq!(
                out_of(&m).to_bits(),
                want.to_bits(),
                "{op:?} {rows}x{cols}, {w} slots"
            );
        }
    }
}

/// The expression form cannot fault, so the CPU folds it in one pass too (no
/// `terms` scratch or stage); an arg extremum keeps the stage.
#[test]
fn expression_term_fuses_on_the_cpu_and_keeps_the_stage_for_arg_extrema() {
    let values = [3.0, -2.0, 1.0, 4.0, 0.0];
    let mut cpu = spec(FoldOp::Sum, Determinism::Bounded, GridCombine::TwoStage);
    cpu.term = Some(row_term());
    let target = Target::cranelift();
    let program = build(&cpu, &target, KernelTier::Default).unwrap();
    assert_eq!(program.stages.len(), 2);
    assert!(
        program
            .scratch
            .iter()
            .all(|scratch| scratch.name != "terms"),
        "no terms scratch"
    );
    validate(&program, &target).unwrap();
    let mut m = memory(&values, 1, 5);
    run(&program, &mut m).unwrap();
    assert_eq!(out_of(&m), 12.0);

    for op in [FoldOp::ArgMax, FoldOp::ArgMin] {
        let target = Target::metal();
        let mut s = arg_spec(op, GridCombine::TwoStage);
        s.term = Some(row_term());
        let program = build(&s, &target, KernelTier::Default).unwrap();
        assert_eq!(program.stages.len(), 3, "{op:?}");
        assert!(
            program
                .scratch
                .iter()
                .any(|scratch| scratch.name == "terms")
        );
        validate(&program, &target).unwrap();
        let mut m = arg_memory(&values, 1, 5);
        run(&program, &mut m).unwrap();
        assert_eq!(arg_of(&m), if op == FoldOp::ArgMax { 3 } else { 1 });
    }
}

#[test]
fn conditional_pure_terms_fuse_but_unproved_integer_division_stays_staged() {
    use radix_kir::build::expr::{div, lit_int, select};
    let target = Target::metal();
    let mut s = spec(
        FoldOp::Sum,
        Determinism::Deterministic,
        GridCombine::TwoStage,
    );
    let mut term = row_term();
    let element = radix_kir::Expr::Var(term.element);
    let choice = VarId(TERM_VAR_BASE + 10);
    term.block.push(Stmt::Let {
        var: choice,
        value: select(
            lt(element.clone(), lit_f32(0.0)),
            element.clone(),
            lit_f32(1.0),
        ),
    });
    term.value = mul(radix_kir::Expr::Var(choice), lit_f32(2.0));
    s.term = Some(term.clone());
    let p = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(p.stages.len(), 2);
    assert!(p.scratch.iter().all(|scratch| scratch.name != "terms"));
    validate(&p, &target).unwrap();
    let values = [-2.0, 0.0, 3.0, -4.0];
    let mut m = memory(&values, 2, 2);
    run(&p, &mut m).unwrap();
    assert_eq!(out_of(&m), -8.0);

    let zero = lit_int(ScalarType::I64, 0);
    term.block.push(Stmt::Let {
        var: VarId(TERM_VAR_BASE + 11),
        value: select(
            lt(element, lit_f32(0.0)),
            lit_int(ScalarType::I64, 1),
            div(lit_int(ScalarType::I64, 1), zero),
        ),
    });
    s.term = Some(term);
    // The unproved integer division retains element-indexed lanes.
    let p = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(p.stages.len(), 3);
    assert!(p.stages[0].kernel().unwrap().name.ends_with(".terms"));
    validate(&p, &target).unwrap();
}

#[test]
fn bitwise_terms_fuse_but_negative_shifts_keep_the_terms_stage() {
    use radix_kir::build::expr::{bit_not, bit_xor, bitcast, lit_int, lit_u32, not, select, shr};
    let target = Target::metal();
    let mut s = spec(
        FoldOp::Sum,
        Determinism::Deterministic,
        GridCombine::TwoStage,
    );
    let mut term = row_term();
    let bits = bitcast(radix_kir::Expr::Var(term.element), ScalarType::U32);
    term.block.push(Stmt::Let {
        var: VarId(TERM_VAR_BASE + 9),
        value: bit_not(bit_xor(bits.clone(), lit_u32(0x7fff_ffff))),
    });
    let value = bitcast(bits, ScalarType::F32);
    term.value = select(not(lt(value.clone(), lit_f32(0.0))), value, lit_f32(0.0));
    s.term = Some(term.clone());
    let p = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(p.stages.len(), 2);
    assert!(p.scratch.iter().all(|scratch| scratch.name != "terms"));
    validate(&p, &target).unwrap();
    let mut m = memory(&[1.0, -2.0, 3.0, 4.0], 2, 2);
    run(&p, &mut m).unwrap();
    assert_eq!(out_of(&m), 8.0);

    term.value = convert(
        bit_xor(lit_int(ScalarType::I64, 5), lit_int(ScalarType::I64, 6)),
        ScalarType::F32,
    );
    s.term = Some(term.clone());
    let p = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(p.stages.len(), 2);
    validate(&p, &target).unwrap();
    let mut m = memory(&[1.0, -2.0, 3.0, 4.0], 2, 2);
    run(&p, &mut m).unwrap();
    assert_eq!(out_of(&m), 12.0);

    term.block.push(Stmt::Let {
        var: VarId(TERM_VAR_BASE + 10),
        value: shr(lit_int(ScalarType::I64, 1), lit_int(ScalarType::I64, -1)),
    });
    s.term = Some(term);
    // A potentially faulting integer shift keeps element-indexed lanes.
    let p = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(p.stages.len(), 3);
    assert!(p.stages[0].kernel().unwrap().name.ends_with(".terms"));
    validate(&p, &target).unwrap();
}

#[test]
fn faulting_intermediate_expressions_stay_out_of_the_fold_element() {
    use radix_kir::build::expr::{div, lit_int};
    let target = Target::metal();
    let int = |n| lit_int(ScalarType::I64, n);
    // `u64::MAX + 1` leaves ruling 17's envelope, so the intermediate faults;
    // `i64::MAX + 1` stays inside it and needs no stage.
    for expression in [div(int(1), int(0)), add(int(u64::MAX as i128), int(1))] {
        for used in [false, true] {
            let mut s = spec(OPS[0], Determinism::Deterministic, GridCombine::TwoStage);
            let mut term = row_term();
            let var = VarId(TERM_VAR_BASE + 10);
            term.block.push(Stmt::Let {
                var,
                value: expression.clone(),
            });
            if used {
                term.value = convert(radix_kir::Expr::Var(var), ScalarType::F32);
            }
            s.term = Some(term);
            // A float result does not make an integer intermediate safe.
            // Hand-built overflow is checked on stage shape, not validated.
            let p = build(&s, &target, KernelTier::Default).expect("builds");
            assert_eq!(p.stages.len(), 3);
            assert!(p.stages[0].kernel().unwrap().name.ends_with(".terms"));
        }
    }
}

#[test]
fn float_statement_terms_prove_nested_integer_intermediates() {
    use radix_kir::build::expr::{lit_int, scalar_of, shr};
    use radix_kir::ir::{ArithOp, Expr};
    let target = Target::metal();
    let mut s = spec(FoldOp::Max, Determinism::Bounded, GridCombine::TwoStage);
    let mut term = row_term();
    term.captures = vec![TermCapture::Scalar {
        name: "scale".into(),
        ty: ScalarType::F32,
    }];
    let integer = VarId(TERM_VAR_BASE + 10);
    let integer_expr =
        |op| Expr::arith(op, lit_int(ScalarType::I64, 7), lit_int(ScalarType::I64, 1));
    term.block = vec![Stmt::Let {
        var: integer,
        value: integer_expr(ArithOp::WrapAdd),
    }];
    term.value = add(
        convert(Expr::Var(integer), ScalarType::F32),
        scalar_of("scale"),
    );
    s.term = Some(term.clone());
    let fused = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(fused.stages.len(), 2);
    validate(&fused, &target).unwrap();
    let mut mem = memory(&[1.0, 2.0], 1, 2).with_scalar("scale", radix_kir_oracle::Value::F32(2.0));
    run(&fused, &mut mem).unwrap();
    assert_eq!(out_of(&mem), 10.0);

    // Examine both branches, including an unused integer expression and a
    // float-to-integer conversion whose result would then become a float.
    for unsafe_expr in [
        shr(lit_int(ScalarType::I64, 1), lit_int(ScalarType::I64, -1)),
        integer_expr(ArithOp::Mul),
        convert(Expr::Var(term.element), ScalarType::I64),
    ] {
        let mut unsafe_term = term.clone();
        unsafe_term.block.push(Stmt::If {
            cond: lt(Expr::Var(term.element), lit_f32(0.0)),
            then_block: vec![],
            else_block: vec![Stmt::Let {
                var: VarId(TERM_VAR_BASE + 11),
                value: unsafe_expr,
            }],
        });
        s.term = Some(unsafe_term);
        let staged = build(&s, &target, KernelTier::Default).unwrap();
        assert!(staged.stages[0].kernel().unwrap().name.ends_with(".terms"));
        assert_eq!(staged.stages.len(), 3);
    }
}

#[test]
fn expression_term_and_tensor_capture_fallback_have_equal_extrema_bits() {
    let target = Target::metal();
    for op in [FoldOp::Max, FoldOp::Min] {
        let mut fused = spec(op, Determinism::Bounded, GridCombine::TwoStage);
        let mut term = row_term();
        // Preserve the bit pattern, including signed zero and NaN.
        term.value = mul(radix_kir::Expr::Var(term.element), lit_f32(1.0));
        fused.term = Some(term.clone());
        let mut staged = fused.clone();
        term.captures.push(TermCapture::Tensor {
            name: "t".into(),
            elem: ScalarType::F32,
            axes: vec![],
            static_count: None,
            static_extents: None,
        });
        staged.term = Some(term);
        let fused = build(&fused, &target, KernelTier::Default).unwrap();
        let staged = build(&staged, &target, KernelTier::Default).unwrap();
        validate(&fused, &target).unwrap();
        validate(&staged, &target).unwrap();
        assert_eq!(fused.stages.len(), 2);
        assert_eq!(staged.stages.len(), 3);
        for n in [1, 5, 129, 300, 1000] {
            for special in [f32::NAN, 0.0, -0.0] {
                let mut values = vec![special; n];
                if n > 1 {
                    values[n / 2] = -special;
                }
                let input = memory(&values, 1, n as u64).with_buffer("t", Buffer::from_f32(&[0.0]));
                let mut a = input.clone();
                let mut b = input;
                run(&fused, &mut a).unwrap();
                run(&staged, &mut b).unwrap();
                assert_eq!(
                    out_of(&a).to_bits(),
                    out_of(&b).to_bits(),
                    "{op:?}, {n}, {special:?}"
                );
                let w = slots(&Size::lit(n as u64), &target)
                    .eval(&radix_kir::NamedExtents::new())
                    .unwrap();
                let terms: Vec<f32> = values.iter().map(|v| v * 1.0).collect();
                let expected = defined_grid_fold(op, &terms, GRID_FOLD_PARTIALS, w as u32).unwrap();
                assert_eq!(
                    out_of(&a).to_bits(),
                    expected.to_bits(),
                    "reference {op:?}, {n}, {special:?}"
                );
            }
        }
    }
}

/// A term with statements and a scalar capture — not one pure expression —
/// computes inside validation step 1: no `*.terms` launch ahead of the fold. Its bits
/// equal the separate terms stage's for maxima and minima, over NaN, signed
/// zeros and the odd sizes, in both combine forms.
#[test]
fn a_statement_fused_term_and_a_separate_terms_stage_give_the_same_bits() {
    let scale = 2.0f32;
    let term_of = |v: f32| (if v < 0.0 { 0.0 } else { v / scale }) + scale;
    let target = Target::metal();
    for op in [FoldOp::Max, FoldOp::Min] {
        for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
            let determinism = if combine == GridCombine::TwoStage {
                Determinism::Deterministic
            } else {
                Determinism::Bounded
            };
            let mut fused = spec(op, determinism, combine);
            let mut term = row_term();
            let v = VarId(TERM_VAR_BASE + 10);
            term.captures = vec![TermCapture::Scalar {
                name: "scale".into(),
                ty: ScalarType::F32,
            }];
            term.block = vec![
                Stmt::Var {
                    var: v,
                    ty: radix_kir::Type::Scalar(ScalarType::F32),
                },
                Stmt::If {
                    cond: lt(radix_kir::Expr::Var(term.element), lit_f32(0.0)),
                    then_block: vec![Stmt::Assign {
                        var: v,
                        value: lit_f32(0.0),
                    }],
                    else_block: vec![Stmt::Assign {
                        var: v,
                        value: radix_kir::build::expr::div(
                            radix_kir::Expr::Var(term.element),
                            radix_kir::build::expr::scalar_of("scale"),
                        ),
                    }],
                },
            ];
            term.value = add(
                radix_kir::Expr::Var(v),
                radix_kir::build::expr::scalar_of("scale"),
            );
            fused.term = Some(term.clone());
            // The unfused form: a tensor capture keeps the separate terms stage.
            let mut staged = fused.clone();
            term.captures.push(TermCapture::Tensor {
                name: "t".into(),
                elem: ScalarType::F32,
                axes: vec![],
                static_count: None,
                static_extents: None,
            });
            staged.term = Some(term);
            let fused = build(&fused, &target, KernelTier::Default).unwrap();
            let staged = build(&staged, &target, KernelTier::Default).unwrap();
            validate(&fused, &target).unwrap_or_else(|e| panic!("{op:?} {combine:?} fused: {e:?}"));
            validate(&staged, &target)
                .unwrap_or_else(|e| panic!("{op:?} {combine:?} staged: {e:?}"));
            // The fused form has one launch fewer: no `*.terms` stage ahead
            // of the fold, in either combine form.
            let (fused_stages, staged_stages) = if combine == GridCombine::TwoStage {
                (2, 3)
            } else {
                (1, 2)
            };
            assert_eq!(fused.stages.len(), fused_stages, "{op:?} {combine:?}");
            assert_eq!(staged.stages.len(), staged_stages, "{op:?} {combine:?}");
            assert!(
                fused
                    .stages
                    .iter()
                    .all(|stage| !stage.kernel().unwrap().name.ends_with(".terms"))
            );
            // The oracle refuses the single pass's atomics, so the bits are
            // checked in the two-stage form; the single pass is built,
            // validated and printed, and its stage count shows the fused term.
            if combine == GridCombine::TwoStage {
                for n in [1, 5, 129, 300, 1000] {
                    for special in [f32::NAN, 0.0, -0.0] {
                        let mut values = vec![special; n];
                        if n > 1 {
                            values[n / 2] = -special;
                        }
                        let input = memory(&values, 1, n as u64)
                            .with_buffer("t", Buffer::from_f32(&[0.0]))
                            .with_scalar("scale", radix_kir_oracle::Value::F32(scale));
                        let mut a = input.clone();
                        let mut b = input;
                        run(&fused, &mut a).unwrap();
                        run(&staged, &mut b).unwrap();
                        assert_eq!(
                            out_of(&a).to_bits(),
                            out_of(&b).to_bits(),
                            "{op:?} {combine:?}, {n}, {special:?}"
                        );
                        let w = slots(&Size::lit(n as u64), &target)
                            .eval(&radix_kir::NamedExtents::new())
                            .unwrap();
                        let terms: Vec<f32> = values.iter().copied().map(term_of).collect();
                        let expected =
                            defined_grid_fold(op, &terms, GRID_FOLD_PARTIALS, w as u32).unwrap();
                        assert_eq!(
                            out_of(&a).to_bits(),
                            expected.to_bits(),
                            "reference {op:?} {combine:?}, {n}, {special:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Discarded padded loads must remain within the slot, even though the fold
/// selects an identity afterwards. Workgroups cannot synchronize each other.
#[test]
fn fused_sum_and_product_clamp_padded_loads_to_the_owning_slot() {
    use radix_kir::build::expr::{group_x, lit_u64, scalar_of};
    use radix_kir::ir::{ArithOp, Expr, Place};

    fn term_load_indices(expr: &Expr, indices: &mut Vec<Expr>) {
        if let Expr::Load {
            from: Place::Scratch { name, index },
            ..
        } = expr
            && name == "terms"
        {
            indices.push((**index).clone());
        }
        for child in expr.children() {
            term_load_indices(child, indices);
        }
    }
    let target = Target::metal();
    for op in [FoldOp::Sum, FoldOp::Product] {
        for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
            let mut s = spec(op, Determinism::Bounded, combine);
            let mut term = row_term();
            term.captures = vec![TermCapture::Scalar {
                name: "scale".into(),
                ty: ScalarType::F32,
            }];
            term.value = mul(Expr::Var(term.element), scalar_of("scale"));
            s.term = Some(term.clone());
            let fused = build(&s, &target, KernelTier::Default).unwrap();
            assert!(
                fused
                    .stages
                    .iter()
                    .all(|stage| !stage.kernel().unwrap().name.ends_with(".terms"))
            );
            validate(&fused, &target).unwrap();
            let body = &fused.stages[0].kernel().unwrap().body;
            let expected_offset = Expr::arith(
                ArithOp::WrapMul,
                convert(group_x(), ScalarType::U64),
                lit_u64(u64::from(GRID_FOLD_PARTIALS)),
            );
            let offset = body
                .iter()
                .find_map(|stmt| match stmt {
                    Stmt::Let { var, value } if *value == expected_offset => Some(*var),
                    _ => None,
                })
                .expect("slot offset binding");
            let mut indices = Vec::new();
            for stmt in body {
                if let Stmt::Fold(fold) = stmt {
                    term_load_indices(&fold.domain.elem, &mut indices);
                }
            }
            assert!(!indices.is_empty());
            for index in indices {
                assert!(
                    matches!(index, Expr::Select { otherwise, .. } if *otherwise == Expr::Var(offset)),
                    "padded load must use the slot's first cell"
                );
            }
            term.captures.push(TermCapture::Tensor {
                name: "t".into(),
                elem: ScalarType::F32,
                axes: vec![],
                static_count: None,
                static_extents: None,
            });
            s.term = Some(term);
            let staged = build(&s, &target, KernelTier::Default).unwrap();
            validate(&staged, &target).unwrap();
            if combine == GridCombine::TwoStage {
                for n in [1, 5, 129, 300, 1000] {
                    let values = vec![1.0; n];
                    let input = memory(&values, 1, n as u64)
                        .with_scalar("scale", radix_kir_oracle::Value::F32(1.0))
                        .with_buffer("t", Buffer::from_f32(&[0.0]));
                    let mut a = input.clone();
                    let mut b = input;
                    run(&fused, &mut a).unwrap();
                    run(&staged, &mut b).unwrap();
                    assert_eq!(out_of(&a).to_bits(), out_of(&b).to_bits(), "{op:?} {n}");
                }
            }
        }
    }
}

#[test]
fn integer_statement_term_with_capture_fuses_and_matches_staged() {
    use radix_kir::build::expr::scalar_of;
    let target = Target::metal();
    for op in [FoldOp::Max, FoldOp::Min, FoldOp::Sum] {
        for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
            let mut s = spec(op, Determinism::Bounded, combine);
            s.elem = ScalarType::I32;
            s.output_elem = ScalarType::I64;
            let mut term = row_term();
            term.element_scalar = ScalarType::I64;
            term.value_scalar = ScalarType::I64;
            term.captures = vec![TermCapture::Scalar {
                name: "limit".into(),
                ty: ScalarType::I64,
            }];
            let v = VarId(TERM_VAR_BASE + 10);
            let element = radix_kir::Expr::Var(term.element);
            term.block = vec![
                Stmt::Var {
                    var: v,
                    ty: radix_kir::Type::Scalar(ScalarType::I64),
                },
                Stmt::If {
                    cond: lt(element.clone(), scalar_of("limit")),
                    then_block: vec![Stmt::Assign {
                        var: v,
                        value: element,
                    }],
                    else_block: vec![Stmt::Assign {
                        var: v,
                        value: scalar_of("limit"),
                    }],
                },
            ];
            term.value = radix_kir::Expr::Var(v);
            s.term = Some(term.clone());
            let fused = build(&s, &target, KernelTier::Default).unwrap();
            term.captures.push(TermCapture::Tensor {
                name: "t".into(),
                elem: ScalarType::I32,
                axes: vec![],
                static_count: None,
                static_extents: None,
            });
            s.term = Some(term);
            let staged = build(&s, &target, KernelTier::Default).unwrap();
            assert_eq!(fused.stages.len() + 1, staged.stages.len());
            assert!(
                fused
                    .stages
                    .iter()
                    .all(|stage| !stage.kernel().unwrap().name.ends_with(".terms"))
            );
            validate(&fused, &target).unwrap();
            validate(&staged, &target).unwrap();
            if combine == GridCombine::TwoStage {
                for n in [1, 5, 129, 300, 1000] {
                    let values: Vec<i64> = (0..n).map(|i| i as i64 % 19 - 9).collect();
                    let input = int_memory(ScalarType::I32, ScalarType::I64, &values, 1, n as u64)
                        .with_buffer("t", int_buffer(ScalarType::I32, &[0]))
                        .with_scalar("limit", radix_kir_oracle::Value::Int(3));
                    let mut a = input.clone();
                    let mut b = input;
                    run(&fused, &mut a).unwrap();
                    run(&staged, &mut b).unwrap();
                    let expected =
                        int_reference(op, &values.iter().map(|v| (*v).min(3)).collect::<Vec<_>>());
                    assert_eq!(int_cell(a.buffer("out").unwrap(), 1), expected);
                    assert_eq!(
                        int_cell(a.buffer("out").unwrap(), 1),
                        int_cell(b.buffer("out").unwrap(), 1)
                    );
                }
            }
        }
    }
}

#[test]
fn boolean_statement_operators_fuse_and_match_staged() {
    use radix_kir::build::expr::scalar_of;
    use radix_kir::ir::{ArithOp, Expr};
    let target = Target::metal();
    for op in [ArithOp::And, ArithOp::Or] {
        for flag in [false, true] {
            let mut s = spec(FoldOp::Any, Determinism::Bounded, GridCombine::TwoStage);
            s.elem = ScalarType::Bool;
            s.output_elem = ScalarType::Bool;
            let mut term = row_term();
            term.element_scalar = ScalarType::Bool;
            term.value_scalar = ScalarType::Bool;
            term.captures = vec![TermCapture::Scalar {
                name: "flag".into(),
                ty: ScalarType::Bool,
            }];
            let v = VarId(TERM_VAR_BASE + 10);
            term.block = vec![Stmt::Let {
                var: v,
                value: Expr::arith(op, Expr::Var(term.element), scalar_of("flag")),
            }];
            term.value = Expr::Var(v);
            s.term = Some(term.clone());
            let fused = build(&s, &target, KernelTier::Default).unwrap();
            assert_eq!(fused.stages.len(), 2, "{op:?}");
            validate(&fused, &target).unwrap();
            term.captures.push(TermCapture::Tensor {
                name: "t".into(),
                elem: ScalarType::Bool,
                axes: vec![],
                static_count: None,
                static_extents: None,
            });
            s.term = Some(term);
            let staged = build(&s, &target, KernelTier::Default).unwrap();
            assert_eq!(staged.stages.len(), 3);
            validate(&staged, &target).unwrap();
            for values in [[false, false, false], [false, true, false]] {
                let input = boolean_memory(&values)
                    .with_buffer("t", Buffer::zeroed(ScalarType::Bool, 1))
                    .with_scalar("flag", Value::Bool(flag));
                let mut a = input.clone();
                let mut b = input;
                run(&fused, &mut a).unwrap();
                run(&staged, &mut b).unwrap();
                let expected = if op == ArithOp::And {
                    values.iter().any(|v| *v && flag)
                } else {
                    values.iter().any(|v| *v || flag)
                };
                assert_eq!(out_bool(&a), expected, "{op:?} {flag} {values:?}");
                assert_eq!(out_bool(&b), expected, "{op:?} {flag} {values:?}");
            }
        }
    }
}

#[test]
fn statement_term_with_safe_loops_fuses() {
    use radix_kir::build::expr::{lit_u32, scalar_of};
    use radix_kir::ir::{ArithOp, Expr};
    let target = Target::metal();
    let mut s = spec(FoldOp::Max, Determinism::Bounded, GridCombine::TwoStage);
    s.elem = ScalarType::I32;
    s.output_elem = ScalarType::I64;
    let mut term = row_term();
    term.element_scalar = ScalarType::I64;
    term.value_scalar = ScalarType::I64;
    term.captures = vec![TermCapture::Scalar {
        name: "increment".into(),
        ty: ScalarType::I64,
    }];
    let accum = VarId(TERM_VAR_BASE + 10);
    let index = VarId(TERM_VAR_BASE + 11);
    term.block = vec![
        Stmt::Var {
            var: accum,
            ty: radix_kir::Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: accum,
            value: Expr::Var(term.element),
        },
        Stmt::For {
            var: index,
            from: lit_u32(0),
            to: lit_u32(2),
            step: Size::lit(1),
            law: None,
            body: vec![Stmt::Loop {
                body: vec![
                    Stmt::Assign {
                        var: accum,
                        value: Expr::arith(
                            ArithOp::WrapAdd,
                            Expr::Var(accum),
                            scalar_of("increment"),
                        ),
                    },
                    Stmt::Break,
                ],
            }],
        },
    ];
    term.value = Expr::Var(accum);
    s.term = Some(term.clone());
    let fused = build(&s, &target, KernelTier::Default).unwrap();
    assert!(
        fused
            .stages
            .iter()
            .all(|stage| !stage.kernel().unwrap().name.ends_with(".terms"))
    );
    validate(&fused, &target).unwrap();
    s.combine = GridCombine::LastWorkgroup;
    let single_pass = build(&s, &target, KernelTier::Default).unwrap();
    assert!(
        single_pass
            .stages
            .iter()
            .all(|stage| !stage.kernel().unwrap().name.ends_with(".terms"))
    );
    validate(&single_pass, &target).unwrap();
    s.combine = GridCombine::TwoStage;
    term.captures.push(TermCapture::Tensor {
        name: "t".into(),
        elem: ScalarType::I32,
        axes: vec![],
        static_count: None,
        static_extents: None,
    });
    s.term = Some(term.clone());
    let staged = build(&s, &target, KernelTier::Default).unwrap();
    validate(&staged, &target).unwrap();
    let input = int_memory(ScalarType::I32, ScalarType::I64, &[1, 2, 3], 1, 3)
        .with_buffer("t", int_buffer(ScalarType::I32, &[0]))
        .with_scalar("increment", radix_kir_oracle::Value::Int(3));
    let mut a = input.clone();
    let mut b = input;
    run(&fused, &mut a).unwrap();
    run(&staged, &mut b).unwrap();
    assert_eq!(int_cell(a.buffer("out").unwrap(), 1), 9);
    assert_eq!(
        int_cell(a.buffer("out").unwrap(), 1),
        int_cell(b.buffer("out").unwrap(), 1)
    );
    // An unsafe integer operation nested in the loop still uses element lanes.
    term.captures.pop();
    if let Stmt::For { body, .. } = &mut term.block[2] {
        if let Stmt::Loop { body } = &mut body[0] {
            if let Stmt::Assign { value, .. } = &mut body[0] {
                *value = Expr::arith(ArithOp::Div, Expr::Var(accum), scalar_of("increment"));
            }
        }
    }
    s.term = Some(term);
    let fallback = build(&s, &target, KernelTier::Default).unwrap();
    assert!(
        fallback.stages[0]
            .kernel()
            .unwrap()
            .name
            .ends_with(".terms")
    );
}

#[test]
fn statement_term_with_constant_wrapping_shift_fuses() {
    use radix_kir::build::expr::{lit_int, scalar_of};
    use radix_kir::ir::{ArithOp, Expr};
    let target = Target::metal();
    for count in [0, 1, 63, -1, 64] {
        let mut s = spec(FoldOp::Max, Determinism::Bounded, GridCombine::TwoStage);
        s.elem = ScalarType::I32;
        s.output_elem = ScalarType::I64;
        let mut term = row_term();
        term.element_scalar = ScalarType::I64;
        term.value_scalar = ScalarType::I64;
        term.captures = vec![TermCapture::Scalar {
            name: "shifted".into(),
            ty: ScalarType::I64,
        }];
        let shifted = VarId(TERM_VAR_BASE + 10);
        term.block = vec![Stmt::Let {
            var: shifted,
            value: Expr::arith(
                ArithOp::WrapShl,
                scalar_of("shifted"),
                lit_int(ScalarType::I64, count),
            ),
        }];
        term.value = Expr::Var(shifted);
        s.term = Some(term.clone());
        let fused = build(&s, &target, KernelTier::Default).unwrap();
        let should_fuse = (0..=63).contains(&count);
        assert_eq!(fused.stages.len(), if should_fuse { 2 } else { 3 });
        validate(&fused, &target).unwrap();
        if should_fuse {
            term.captures.push(TermCapture::Tensor {
                name: "t".into(),
                elem: ScalarType::I32,
                axes: vec![],
                static_count: None,
                static_extents: None,
            });
            s.term = Some(term);
            let staged = build(&s, &target, KernelTier::Default).unwrap();
            validate(&staged, &target).unwrap();
            let input = int_memory(ScalarType::I32, ScalarType::I64, &[1, 2, 3], 1, 3)
                .with_buffer("t", int_buffer(ScalarType::I32, &[0]))
                .with_scalar("shifted", radix_kir_oracle::Value::Int(3));
            let mut a = input.clone();
            let mut b = input;
            run(&fused, &mut a).unwrap();
            run(&staged, &mut b).unwrap();
            assert_eq!(
                int_cell(a.buffer("out").unwrap(), 1),
                int_cell(b.buffer("out").unwrap(), 1)
            );
        }
    }

    // A runtime count can be negative, and an exact left shift can overflow.
    for (op, count) in [
        (ArithOp::WrapShl, scalar_of("shifted")),
        (ArithOp::Shl, lit_int(ScalarType::I64, 1)),
    ] {
        let mut s = spec(FoldOp::Max, Determinism::Bounded, GridCombine::TwoStage);
        s.elem = ScalarType::I32;
        s.output_elem = ScalarType::I64;
        let mut term = row_term();
        term.element_scalar = ScalarType::I64;
        term.value_scalar = ScalarType::I64;
        term.captures = vec![TermCapture::Scalar {
            name: "shifted".into(),
            ty: ScalarType::I64,
        }];
        term.value = Expr::arith(op, Expr::Var(term.element), count);
        s.term = Some(term);
        let staged = build(&s, &target, KernelTier::Default).unwrap();
        assert!(staged.stages[0].kernel().unwrap().name.ends_with(".terms"));
    }
}

/// The A2 `wave_speed` term shape: a record capture, a four-lane vector
/// element, the inlined helper's early-return branch and float-only
/// arithmetic. It meets the fusion gate, so validation step 1 computes it in both
/// combine forms — no `*.terms` launch — and folds the same bits as the
/// reference.
#[test]
fn an_a2_shaped_speed_term_fuses_into_stage_one() {
    use radix_kir::build::expr::{field_of, math1};
    use radix_kir::ir::MathFn;
    use radix_kir::types::{Field, Record};
    let record = Record {
        name: "Params".into(),
        size: 8,
        align: 4,
        fields: vec![
            Field {
                name: "g".into(),
                offset: 0,
                ty: radix_kir::Type::Scalar(ScalarType::F32),
            },
            Field {
                name: "h_dry".into(),
                offset: 4,
                ty: radix_kir::Type::Scalar(ScalarType::F32),
            },
        ],
    };
    let speed_of = |s: &[f32; 4], g: f32, h_dry: f32| -> f32 {
        // vel: a dry cell stands still; the branch of the inlined helper.
        let (u, v) = if s[0] < h_dry {
            (0.0, 0.0)
        } else {
            (s[1] / s[0], s[2] / s[0])
        };
        u.abs() + v.abs() + (g * s[0]).sqrt()
    };
    let target = Target::metal();
    for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
        let determinism = if combine == GridCombine::TwoStage {
            Determinism::Deterministic
        } else {
            Determinism::Bounded
        };
        let mut s = spec(FoldOp::Max, determinism, combine);
        let coords = vec![VarId(TERM_VAR_BASE), VarId(TERM_VAR_BASE + 1)];
        let element = VarId(TERM_VAR_BASE + 2);
        let lane = |k: u32| radix_kir::Expr::Var(VarId(element.0 + k));
        let u = VarId(TERM_VAR_BASE + 10);
        let v = VarId(TERM_VAR_BASE + 11);
        let term = TermStage {
            value: add(
                math1(MathFn::Sqrt, mul(field_of("p", "g"), lane(0))),
                add(
                    math1(MathFn::Abs, radix_kir::Expr::Var(u)),
                    math1(MathFn::Abs, radix_kir::Expr::Var(v)),
                ),
            ),
            coords,
            element,
            element_scalar: ScalarType::F32,
            element_lanes: 4,
            block: vec![
                Stmt::Var {
                    var: u,
                    ty: radix_kir::Type::Scalar(ScalarType::F32),
                },
                Stmt::Var {
                    var: v,
                    ty: radix_kir::Type::Scalar(ScalarType::F32),
                },
                Stmt::If {
                    cond: lt(lane(0), field_of("p", "h_dry")),
                    then_block: vec![
                        Stmt::Assign {
                            var: u,
                            value: lit_f32(0.0),
                        },
                        Stmt::Assign {
                            var: v,
                            value: lit_f32(0.0),
                        },
                    ],
                    else_block: vec![
                        Stmt::Assign {
                            var: u,
                            value: radix_kir::build::expr::div(lane(1), lane(0)),
                        },
                        Stmt::Assign {
                            var: v,
                            value: radix_kir::build::expr::div(lane(2), lane(0)),
                        },
                    ],
                },
            ],
            value_scalar: ScalarType::F32,
            captures: vec![TermCapture::Record {
                name: "p".into(),
                record: record.clone(),
            }],
        };
        s.term = Some(term);
        let p = build(&s, &target, KernelTier::Default).unwrap();
        // One launch fewer: the term computes in validation step 1, not a `*.terms` stage.
        let stages = if combine == GridCombine::TwoStage {
            2
        } else {
            1
        };
        assert_eq!(p.stages.len(), stages, "{combine:?}");
        assert!(
            p.stages
                .iter()
                .all(|stage| !stage.kernel().unwrap().name.ends_with(".terms"))
        );
        validate(&p, &target).unwrap_or_else(|e| panic!("{combine:?}: {e:?}"));
        // The fold: a source of four-lane vector elements. The oracle refuses
        // the single pass's atomics, so only the two-stage form runs; the
        // single pass is built and validated above.
        if combine == GridCombine::LastWorkgroup {
            continue;
        }
        let rows = 1u64;
        let cols = 300u64;
        let n = usize::try_from(rows * cols).unwrap();
        let cells: Vec<f32> = (0..n)
            .flat_map(|i| {
                let h = 0.1 + (i % 7) as f32 * 0.3;
                [h, 0.2 + (i % 5) as f32, 0.4 - (i % 3) as f32, 0.0]
            })
            .collect();
        let mut m = Memory::new()
            .with_buffer("x", Buffer::from_f32(&cells))
            .with_buffer("out", Buffer::zeroed(ScalarType::F32, 4))
            .with_extent("x", 0, rows)
            .with_extent("x", 1, cols)
            .with_record("p", record_bytes(&record, 9.81, 0.05));
        run(&p, &mut m).unwrap();
        let terms: Vec<f32> = (0..n)
            .map(|i| {
                let base = i * 4;
                speed_of(
                    &[
                        cells[base],
                        cells[base + 1],
                        cells[base + 2],
                        cells[base + 3],
                    ],
                    9.81,
                    0.05,
                )
            })
            .collect();
        let w = slots(&Size::lit(n as u64), &target)
            .eval(&radix_kir::NamedExtents::new())
            .unwrap();
        let want = defined_grid_fold(FoldOp::Max, &terms, GRID_FOLD_PARTIALS, w as u32).unwrap();
        assert_eq!(out_of(&m).to_bits(), want.to_bits(), "{combine:?}");
    }
}

/// The record bytes of a two-`f32`-field `Params` record, little-endian.
fn record_bytes(record: &radix_kir::types::Record, g: f32, h_dry: f32) -> Vec<u8> {
    let mut bytes = vec![0u8; record.size as usize];
    for field in &record.fields {
        let value = match field.name.as_str() {
            "g" => g.to_bits(),
            "h_dry" => h_dry.to_bits(),
            _ => unreachable!("a Params record has g and h_dry"),
        };
        bytes[field.offset as usize..field.offset as usize + 4]
            .copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[test]
fn bounded_computed_max_builds_one_metal_stage() {
    let target = Target::metal();
    let mut s = spec(
        FoldOp::Max,
        Determinism::Bounded,
        GridCombine::LastWorkgroup,
    );
    s.term = Some(row_term());
    let program = build(&s, &target, KernelTier::Default).unwrap();
    validate(&program, &target).unwrap();
    assert_eq!(program.stages.len(), 1);
    assert!(
        program
            .stages
            .iter()
            .all(|stage| !stage.kernel().unwrap().name.ends_with(".terms"))
    );
    assert!(
        program
            .scratch
            .iter()
            .all(|scratch| scratch.name != "terms")
    );
}

#[test]
fn integer_division_term_keeps_element_indexed_faults() {
    use radix_kir::build::expr::{div, eq, lit_int};
    use radix_kir::ir::FaultRecord;

    let target = Target::metal();
    let mut s = spec(FoldOp::Max, Determinism::Bounded, GridCombine::TwoStage);
    let mut term = row_term();
    let divisor = VarId(TERM_VAR_BASE + 10);
    let value = radix_kir::Expr::Var(divisor);
    term.block = vec![
        Stmt::Let {
            var: divisor,
            value: convert(radix_kir::Expr::Var(term.element), ScalarType::I64),
        },
        Stmt::If {
            cond: eq(value.clone(), lit_int(ScalarType::I64, 0)),
            then_block: vec![Stmt::Fault(FaultRecord {
                code: radix_kir::FAULT_FATAL_ARITHMETIC,
                detail: None,
            })],
            else_block: vec![],
        },
    ];
    term.value = convert(div(lit_int(ScalarType::I64, 12), value), ScalarType::F32);
    s.term = Some(term);
    let p = build(&s, &target, KernelTier::Default).expect("builds");
    validate(&p, &target).expect("validates");
    assert_eq!(p.stages.len(), 3);
    assert!(p.stages[0].kernel().unwrap().faults());
    let mut good = memory(&[1.0, 2.0, 3.0], 1, 3);
    assert!(run(&p, &mut good).unwrap().fault.is_none());
    assert_eq!(out_of(&good), 12.0);
    let mut terms_only = p.clone();
    terms_only.stages.truncate(1);
    let mut m = memory(&[1.0, 2.0, 0.0, 1.0, 2.0, 0.0], 1, 6);
    let report = run(&terms_only, &mut m)
        .unwrap()
        .fault
        .expect("division by zero");
    assert_eq!(report.lane, 2);
    assert!(
        matches!(report.kind, radix_kir_oracle::FaultKind::Explicit { code, .. } if code == radix_kir::FAULT_FATAL_ARITHMETIC)
    );
}

/// The term `table[column]`, the column of a rank-two source read as an index
/// into a captured tensor `t` of four cells; an index outside it is a bounds
/// fault with the index as detail.
fn table_term() -> TermStage {
    use radix_kir::build::expr::{buffer_at, ge, lit_int, load, or};
    use radix_kir::ir::{FaultRecord, Stmt};
    let coords = vec![VarId(TERM_VAR_BASE), VarId(TERM_VAR_BASE + 1)];
    let element = VarId(TERM_VAR_BASE + 2);
    let index = VarId(TERM_VAR_BASE + 3);
    let at = convert(radix_kir::Expr::Var(coords[1]), ScalarType::I64);
    TermStage {
        value: load(buffer_at("t", radix_kir::Expr::Var(index))),
        coords,
        element,
        element_scalar: ScalarType::F32,
        element_lanes: 1,
        block: vec![
            Stmt::Let {
                var: index,
                value: at,
            },
            Stmt::If {
                cond: or(
                    lt(radix_kir::Expr::Var(index), lit_int(ScalarType::I64, 0)),
                    ge(radix_kir::Expr::Var(index), lit_int(ScalarType::I64, 4)),
                ),
                then_block: vec![Stmt::Fault(FaultRecord {
                    code: radix_kir::FAULT_FATAL_BOUNDS,
                    detail: Some(radix_kir::Expr::Var(index)),
                })],
                else_block: Vec::new(),
            },
        ],
        value_scalar: ScalarType::F32,
        captures: vec![TermCapture::Tensor {
            name: "t".into(),
            elem: ScalarType::F32,
            axes: Vec::new(),
            static_count: None,
            static_extents: None,
        }],
    }
}

/// A term that reads a captured tensor folds what it reads, and an element
/// whose index is outside the tensor faults: the lowest faulting element is
/// reported, and the stage has the device fault record.
#[test]
fn a_term_that_reads_a_captured_tensor_folds_it_and_faults_on_an_index_outside_it() {
    let target = Target::metal();
    let mut s = spec(
        FoldOp::Sum,
        Determinism::Deterministic,
        GridCombine::TwoStage,
    );
    s.term = Some(table_term());
    let p = build(&s, &target, KernelTier::Default).expect("builds");
    validate(&p, &target).expect("validates");
    assert_eq!(p.stages.len(), 3, "terms, partials, combine");
    assert!(
        p.stages[0].kernel().expect("kernel stage").faults(),
        "the terms stage can fault"
    );
    assert!(
        !p.stages[1].kernel().expect("kernel stage").faults()
            && !p.stages[2].kernel().expect("kernel stage").faults()
    );
    let table = Buffer::from_f32(&[10.0, 20.0, 30.0, 40.0]);
    let memory =
        |values: &[f32]| memory(values, 1, values.len() as u64).with_buffer("t", table.clone());
    let mut m = memory(&[0.0; 4]);
    let run_ok = run(&p, &mut m).expect("runs");
    assert!(run_ok.fault.is_none());
    assert_eq!(out_of(&m), 10.0 + 20.0 + 30.0 + 40.0);
    // Columns 4 and 5 read past the table: the lowest lane is reported.
    // The later stages would read the cell the faulting lane left unwritten,
    // which a device never reaches (the call ends with the fault).
    let mut terms_only = p.clone();
    terms_only.stages.truncate(1);
    let mut m = memory(&[0.0; 6]);
    let faulted = run(&terms_only, &mut m).expect("runs");
    let report = faulted.fault.expect("an index outside the table faults");
    assert_eq!(report.lane, 4);
    assert!(matches!(
        report.kind,
        radix_kir_oracle::FaultKind::Explicit { code, .. } if code == radix_kir::FAULT_FATAL_BOUNDS
    ));
}

/// A grouped sum or product over a rank-one source of `n` values into `groups`
/// buckets keyed `i % groups`.
fn grouped_spec(op: FoldOp, groups: u64, determinism: Determinism) -> GridReduceSpec {
    let coord = VarId(KEY_VAR_BASE);
    GridReduceSpec {
        virtual_domain: None,
        ordered: false,
        name: "grouped".into(),
        op,
        elem: ScalarType::F32,
        value: radix_kir_lower::lane::ReduceValue::Number,
        term: None,
        group: Some(ScanGroup {
            axes: vec![KeyAxis {
                min: 0,
                extent: groups,
                coords: vec![coord],
                block: Vec::new(),
                value: convert(
                    rem(radix_kir::Expr::Var(coord), lit_u64(groups)),
                    ScalarType::I64,
                ),
            }],
        }),
        group_captures: Vec::new(),
        group_empty: None,
        input: "x".into(),
        output: "out".into(),
        output_elem: ScalarType::F32,
        output_policy: radix_kir::ir::StorePolicy::Plain,
        out_index: radix_kir_lower::grid_reduce::OutIndex::Const(0),
        arg_coords: ArgCoords::Flat,
        count: Size::extent("x", 0),
        determinism,
        combine: GridCombine::TwoStage,
    }
}

#[test]
fn refusal_classes_distinguish_target_limits_from_work_not_done() {
    let target_limit = radix_kir_lower::row_wide::slots_per_row(&Target::cranelift())
        .expect_err("wide rows need a GPU SIMD subgroup");
    assert_eq!(target_limit.class(), RefusalClass::Impossible);

    let target = Target::metal();
    let grouped = grouped_spec(FoldOp::Sum, 2, Determinism::Bounded);
    let mut composed = ProgramBuilder::new("composed", &target, KernelTier::Default);
    let composition_gap = build_into(&grouped, &mut composed, &target)
        .expect_err("grouped reductions are not appendable yet");
    assert_eq!(composition_gap.class(), RefusalClass::NotYet);

    let cpu = Target::cranelift();
    let cpu_limit = build(
        &spec(
            FoldOp::Sum,
            Determinism::Bounded,
            GridCombine::LastWorkgroup,
        ),
        &cpu,
        KernelTier::Default,
    )
    .expect_err("the CPU keeps the two-stage reduction");
    assert_eq!(cpu_limit.class(), RefusalClass::Impossible);
}

/// Each bucket is the fold of its chunk totals, chunk by chunk, ascending: the
/// blocked order of the grouped recipe, bit for bit.
#[test]
fn a_grouped_reduction_folds_each_bucket_in_its_blocked_order() {
    let target = Target::metal();
    for op in [FoldOp::Sum, FoldOp::Product] {
        for groups in [1u64, 7, 300] {
            let p = build(
                &grouped_spec(op, groups, Determinism::Deterministic),
                &target,
                KernelTier::Default,
            )
            .expect("builds");
            validate(&p, &target).unwrap();
            for n in [1usize, 63, 64, 65, 1_000, 4_097] {
                let values = values_for(op, n);
                let mut m = Memory::new()
                    .with_buffer("x", Buffer::from_f32(&values))
                    .with_buffer("out", Buffer::zeroed(ScalarType::F32, groups as usize))
                    .with_extent("x", 0, n as u64);
                run(&p, &mut m).unwrap_or_else(|e| panic!("{op:?} g={groups} n={n}: {e}"));
                let identity = if op == FoldOp::Sum { 0.0f32 } else { 1.0 };
                let apply = |a: f32, b: f32| if op == FoldOp::Sum { a + b } else { a * b };
                let block = BLOCK as usize;
                let groups = groups as usize;
                let chunks = n.div_ceil(block);
                let mut partial = vec![identity; chunks * groups];
                for (i, v) in values.iter().enumerate() {
                    let slot = (i / block) * groups + i % groups;
                    partial[slot] = apply(partial[slot], *v);
                }
                let want: Vec<f32> = (0..groups)
                    .map(|g| {
                        (0..chunks).fold(identity, |acc, c| apply(acc, partial[c * groups + g]))
                    })
                    .collect();
                assert_eq!(
                    m.buffer("out")
                        .unwrap()
                        .f32s()
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{op:?} groups={groups} n={n}"
                );
            }
        }
    }
}

/// A grouped reduction whose term computes folds the computed terms.
#[test]
fn a_grouped_reduction_of_a_computed_term_folds_the_terms() {
    let target = Target::metal();
    let coords = vec![VarId(TERM_VAR_BASE)];
    let element = VarId(TERM_VAR_BASE + 1);
    let mut s = grouped_spec(FoldOp::Sum, 5, Determinism::Deterministic);
    s.term = Some(TermStage {
        value: add(
            radix_kir::Expr::Var(element),
            convert(radix_kir::Expr::Var(coords[0]), ScalarType::F32),
        ),
        coords,
        element,
        element_scalar: ScalarType::F32,
        element_lanes: 1,
        block: Vec::new(),
        value_scalar: ScalarType::F32,
        captures: Vec::new(),
    });
    let p = build(&s, &target, KernelTier::Default).expect("builds");
    let n = 500usize;
    let values: Vec<f32> = (0..n).map(|i| (i % 4) as f32).collect();
    let mut m = Memory::new()
        .with_buffer("x", Buffer::from_f32(&values))
        .with_buffer("out", Buffer::zeroed(ScalarType::F32, 5))
        .with_extent("x", 0, n as u64);
    run(&p, &mut m).unwrap();
    let mut want = [0.0f32; 5];
    for (i, v) in values.iter().enumerate() {
        want[i % 5] += v + i as f32;
    }
    assert_eq!(m.buffer("out").unwrap().f32s(), want.to_vec());
}

/// Every new form validates on every target.
#[test]
fn computed_terms_and_grouped_reductions_validate_on_every_target() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let mut computed = spec(
            FoldOp::Max,
            Determinism::Deterministic,
            GridCombine::TwoStage,
        );
        computed.term = Some(row_term());
        for (label, s) in [
            ("computed", computed),
            (
                "grouped",
                grouped_spec(FoldOp::Sum, 16_384, Determinism::Bounded),
            ),
        ] {
            let p = build(&s, &target, KernelTier::Default).expect("builds");
            validate(&p, &target).unwrap_or_else(|e| panic!("{label} on {}: {e:?}", target.id));
        }
    }
}

// ---------------------------------------------------------------------------
// Argmax and argmin
// ---------------------------------------------------------------------------

const ARGS: [FoldOp; 2] = [FoldOp::ArgMax, FoldOp::ArgMin];

fn arg_spec(op: FoldOp, combine: GridCombine) -> GridReduceSpec {
    let mut spec = spec(op, Determinism::Bounded, combine);
    spec.output_elem = ScalarType::I32;
    spec
}

fn arg_program(op: FoldOp, combine: GridCombine, target: &Target) -> Program {
    build(&arg_spec(op, combine), target, KernelTier::Default).expect("builds")
}

fn arg_memory(values: &[f32], rows: u64, cols: u64) -> Memory {
    Memory::new()
        .with_buffer("x", Buffer::from_f32(values))
        .with_buffer("out", Buffer::zeroed(ScalarType::I32, 4))
        .with_extent("x", 0, rows)
        .with_extent("x", 1, cols)
}

fn arg_of(memory: &Memory) -> i32 {
    memory.buffer("out").unwrap().i32s()[1]
}

/// The language's rule: the greatest (least) value, a number over a NaN, the
/// lowest index of equal values, index zero for an all-NaN source.
fn arg_reference(op: FoldOp, values: &[f32]) -> i32 {
    let mut best = 0;
    for (index, value) in values.iter().enumerate().skip(1) {
        let current = values[best];
        let better = if op == FoldOp::ArgMax {
            *value > current
        } else {
            *value < current
        };
        if !value.is_nan() && (current.is_nan() || better) {
            best = index;
        }
    }
    i32::try_from(best).unwrap()
}

/// Values from a handful of small numbers, so the extremum is tied many
/// times over, in every slot and block.
fn tied(seed: u64, n: usize) -> Vec<f32> {
    data(seed, n, 2.0)
        .into_iter()
        .map(|v| (v * 2.0).round())
        .collect()
}

#[test]
fn an_arg_reduction_is_the_lowest_index_of_the_extremum() {
    // Four targets of slot count: the real cap, and a cap of two and three, so
    // a short source has several elements per slot.
    let mut targets = vec![Target::metal(), capped()];
    let mut three = Target::metal();
    three.fill.grid_partial_cap = 3;
    targets.push(three);
    for target in targets {
        // The oracle models no fences or atomics, so the single pass is run on
        // Metal (`arg_reductions_on_metal_match_the_oracle`) against this stage
        // form's bits.
        for combine in [GridCombine::TwoStage] {
            for op in ARGS {
                let p = arg_program(op, combine, &target);
                for (rows, cols) in SHAPES {
                    let n = usize::try_from(rows * cols).unwrap();
                    for seed in [1, 2, 3] {
                        let values = tied(seed, n);
                        let mut m = arg_memory(&values, rows, cols);
                        run(&p, &mut m).unwrap_or_else(|e| panic!("{op:?} {rows}x{cols}: {e}"));
                        assert_eq!(
                            arg_of(&m),
                            arg_reference(op, &values),
                            "{op:?} {combine:?} {rows}x{cols} seed {seed} cap {}",
                            target.fill.grid_partial_cap
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn equal_extrema_in_different_slots_resolve_to_the_lowest_index() {
    let target = capped();
    let n = 1300usize;
    for op in ARGS {
        let p = arg_program(op, GridCombine::TwoStage, &target);
        let best = if op == FoldOp::ArgMax { 50.0 } else { -50.0 };
        // Two, three and four planted ties: the lowest wins wherever they sit.
        for positions in [
            vec![5, 900],
            vec![900, 5, 1299],
            vec![1299, 650, 651, 0],
            vec![255, 256, 257, 640],
        ] {
            let mut values = data(9, n, 1.0);
            for at in &positions {
                values[*at] = best;
            }
            let mut m = arg_memory(&values, 1, n as u64);
            run(&p, &mut m).unwrap();
            assert_eq!(
                arg_of(&m),
                i32::try_from(*positions.iter().min().unwrap()).unwrap(),
                "{op:?} {positions:?}"
            );
        }
    }
}

#[test]
fn an_arg_reduction_follows_the_nan_and_signed_zero_rules() {
    let n = 1300usize;
    for target in [Target::metal(), capped()] {
        for op in ARGS {
            let p = arg_program(op, GridCombine::TwoStage, &target);
            let run_on = |values: &[f32]| {
                let mut m = arg_memory(values, 1, values.len() as u64);
                run(&p, &mut m).unwrap();
                arg_of(&m)
            };
            // A NaN never wins while a number takes part, wherever it sits.
            let mut values = data(11, n, 3.0);
            for at in [0, 1, 255, 256, 1000, 1299] {
                values[at] = f32::NAN;
            }
            assert_eq!(
                run_on(&values),
                arg_reference(op, &values),
                "{op:?} scattered NaNs"
            );
            // The only number is the winner, however far from the start.
            let mut only = vec![f32::NAN; n];
            only[777] = -1.0e30;
            assert_eq!(run_on(&only), 777, "{op:?} one number");
            // An all-NaN source keeps its first coordinate.
            assert_eq!(run_on(&vec![f32::NAN; n]), 0, "{op:?} all NaN");
            // Zeros of both signs are equal: the lowest index wins.
            let zeros: Vec<f32> = (0..n)
                .map(|i| if i % 3 == 0 { -0.0 } else { 0.0 })
                .collect();
            assert_eq!(run_on(&zeros), 0, "{op:?} zeros");
            let zeros: Vec<f32> = (0..n)
                .map(|i| if i % 3 == 1 { -0.0 } else { 0.0 })
                .collect();
            assert_eq!(run_on(&zeros), 0, "{op:?} zeros, positive first");
            // One element, and the planted extremum at the very end.
            assert_eq!(run_on(&[2.5]), 0, "{op:?} one element");
            let mut last = data(13, n, 1.0);
            last[n - 1] = if op == FoldOp::ArgMax { 9.0 } else { -9.0 };
            assert_eq!(run_on(&last), i32::try_from(n - 1).unwrap(), "{op:?} last");
        }
    }
}

#[test]
fn an_arg_reduction_stores_its_index_in_the_output_cell_type() {
    // The index is widened to a 64-bit cell and kept as a `u32` word.
    for output in [ScalarType::I64, ScalarType::U32, ScalarType::U64] {
        let mut s = arg_spec(FoldOp::ArgMax, GridCombine::TwoStage);
        s.output_elem = output;
        let p = build(&s, &Target::metal(), KernelTier::Default).unwrap();
        let values = tied(4, 600);
        let mut m = Memory::new()
            .with_buffer("x", Buffer::from_f32(&values))
            .with_buffer("out", Buffer::zeroed(output, 4))
            .with_extent("x", 0, 1)
            .with_extent("x", 1, 600);
        run(&p, &mut m).unwrap();
        let bytes = m.buffer("out").unwrap().bytes().to_vec();
        let width = output.size_bytes() as usize;
        let mut cell = [0u8; 8];
        cell[..width].copy_from_slice(&bytes[width..2 * width]);
        assert_eq!(
            u64::from_le_bytes(cell),
            arg_reference(FoldOp::ArgMax, &values) as u64,
            "{output:?}"
        );
    }
}

#[test]
fn an_arg_reduction_keeps_each_slots_winner_beside_its_value() {
    let p = arg_program(FoldOp::ArgMax, GridCombine::TwoStage, &Target::metal());
    assert_eq!(p.stages.len(), 2);
    let names: Vec<&str> = p.scratch.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["partials", "winners"]);
    // The slots are contiguous ranges, not the interleaved blocks of a sum:
    // the folds carry no grid-stage data.
    let dump = radix_kir::dump::dump(&p);
    assert_eq!(dump.matches("grid=none").count(), 2, "{dump}");
    assert!(dump.contains("argmax"), "{dump}");
}

#[test]
fn an_arg_reduction_validates_on_metal() {
    for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
        for op in ARGS {
            let target = Target::metal();
            let p = arg_program(op, combine, &target);
            validate(&p, &target).unwrap_or_else(|e| panic!("{op:?} {combine:?}: {e:?}"));
        }
    }
}

#[test]
fn an_arg_reduction_validates_on_gpu_targets() {
    for target in [Target::nvptx_sm80(), Target::amdgcn_gfx942()] {
        let p = arg_program(FoldOp::ArgMax, GridCombine::TwoStage, &target);
        validate(&p, &target).unwrap_or_else(|e| panic!("{}: {e:?}", target.id));
    }
}

fn row_major_spec(op: FoldOp, combine: GridCombine) -> GridReduceSpec {
    let mut s = arg_spec(op, combine);
    s.arg_coords = ArgCoords::RowMajor { rank: 2 };
    s
}

/// The inputs a coordinate store is checked over: ties, scattered and total
/// NaN, signed zeros, and a planted last extremum.
fn row_major_inputs(op: FoldOp, n: usize) -> Vec<Vec<f32>> {
    let mut nans = tied(3, n);
    for at in (0..n).step_by(7) {
        nans[at] = f32::NAN;
    }
    let zeros: Vec<f32> = (0..n)
        .map(|i| if i % 3 == 0 { -0.0 } else { 0.0 })
        .collect();
    let mut last = vec![f32::NAN; n];
    last[n - 1] = if op == FoldOp::ArgMax { 9.0 } else { -9.0 };
    vec![tied(1, n), tied(2, n), nans, vec![f32::NAN; n], zeros, last]
}

/// A rank-two arg reduction stored as the winner's row-major coordinates: the
/// flat winner of `defined_ordered` split by `cols`.
#[test]
fn a_rank_two_arg_reduction_stores_row_major_coordinates() {
    use radix_kir::fold::defined_ordered;
    let target = Target::metal();
    // The oracle models no atomics, so the single pass is built, validated and
    // printed here and held to the fold's winner on a device
    // (`row_major_coordinates_on_metal_match_the_fold`).
    for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
        for op in ARGS {
            let p = build(&row_major_spec(op, combine), &target, KernelTier::Default)
                .unwrap_or_else(|e| panic!("{op:?} {combine:?}: {e}"));
            validate(&p, &target).unwrap_or_else(|e| panic!("{op:?} {combine:?}: {e:?}"));
            if combine != GridCombine::TwoStage {
                continue;
            }
            for (rows, cols) in SHAPES {
                let n = usize::try_from(rows * cols).unwrap();
                let cols = usize::try_from(cols).unwrap();
                for values in row_major_inputs(op, n) {
                    let mut m = arg_memory(&values, rows, u64::try_from(cols).unwrap());
                    run(&p, &mut m)
                        .unwrap_or_else(|e| panic!("{op:?} {combine:?} {rows}x{cols}: {e}"));
                    let winner = defined_ordered(op, &values, GRID_FOLD_PARTIALS)
                        .expect("an ordered reference")
                        .coordinates[0];
                    let flat = usize::try_from(winner).unwrap();
                    let cells = m.buffer("out").unwrap().i32s();
                    assert_eq!(
                        cells[0], 0,
                        "{op:?} {combine:?} {rows}x{cols}: the base is untouched"
                    );
                    assert_eq!(
                        cells[1],
                        i32::try_from(flat / cols).unwrap(),
                        "{op:?} {combine:?} {rows}x{cols}: row of flat winner {flat}"
                    );
                    assert_eq!(
                        cells[2],
                        i32::try_from(flat % cols).unwrap(),
                        "{op:?} {combine:?} {rows}x{cols}: column of flat winner {flat}"
                    );
                }
            }
        }
    }
    // Every GPU target validates the coordinate tuple KIR.
    for op in ARGS {
        for target in gpu_targets() {
            let p = build(
                &row_major_spec(op, GridCombine::TwoStage),
                &target,
                KernelTier::Default,
            )
            .expect("builds");
            validate(&p, &target).unwrap_or_else(|e| panic!("{op:?} {}: {e:?}", target.id));
        }
    }
}

/// The coordinate tuple is stored through the same path as a flat arg index,
/// so each coordinate takes the destination cell's own integer type.
#[test]
fn a_row_major_coordinate_tuple_takes_the_destination_cell_type() {
    use radix_kir::fold::defined_ordered;
    let target = Target::metal();
    for op in ARGS {
        for output in [
            ScalarType::I32,
            ScalarType::U32,
            ScalarType::I64,
            ScalarType::U64,
        ] {
            let mut s = row_major_spec(op, GridCombine::TwoStage);
            s.output_elem = output;
            let p = build(&s, &target, KernelTier::Default).expect("builds");
            validate(&p, &target).expect("validates");
            let (rows, cols) = (7u64, 143u64);
            let n = usize::try_from(rows * cols).unwrap();
            let cols = usize::try_from(cols).unwrap();
            let mut nans = tied(3, n);
            for at in (0..n).step_by(7) {
                nans[at] = f32::NAN;
            }
            let zeros: Vec<f32> = (0..n)
                .map(|i| if i % 3 == 0 { -0.0 } else { 0.0 })
                .collect();
            for values in [tied(1, n), nans, zeros] {
                let mut m = arg_memory(&values, rows, u64::try_from(cols).unwrap());
                m = m.with_buffer("out", Buffer::zeroed(output, 4));
                run(&p, &mut m).unwrap_or_else(|e| panic!("{op:?} {output:?}: {e}"));
                let winner = defined_ordered(op, &values, GRID_FOLD_PARTIALS)
                    .expect("an ordered reference")
                    .coordinates[0];
                let flat = usize::try_from(winner).unwrap();
                let width = output.size_bytes() as usize;
                let bytes = m.buffer("out").unwrap().bytes().to_vec();
                let cell = |index: usize| {
                    let at = index * width;
                    let mut window = [0u8; 8];
                    window[..width].copy_from_slice(&bytes[at..at + width]);
                    u64::from_le_bytes(window)
                };
                assert_eq!(
                    cell(1),
                    u64::try_from(flat / cols).unwrap(),
                    "{op:?} {output:?}: row of flat winner {flat}"
                );
                assert_eq!(
                    cell(2),
                    u64::try_from(flat % cols).unwrap(),
                    "{op:?} {output:?}: column of flat winner {flat}"
                );
            }
        }
    }
}

fn row_major_rank_three_spec(op: FoldOp, combine: GridCombine) -> GridReduceSpec {
    let mut s = arg_spec(op, combine);
    s.arg_coords = ArgCoords::RowMajor { rank: 3 };
    s.count = Size::Mul(
        Box::new(Size::Mul(
            Box::new(Size::extent("x", 0)),
            Box::new(Size::extent("x", 1)),
        )),
        Box::new(Size::extent("x", 2)),
    );
    s
}

/// A rank-three source peels three coordinates from the same flat winner, last
/// axis first, so the tuple is still row-major over its own shape.
#[test]
fn a_rank_three_arg_reduction_stores_row_major_coordinates() {
    use radix_kir::fold::defined_ordered;
    let target = Target::metal();
    // The single pass is built, validated and printed; the oracle cannot run it
    // (it models no atomics).
    for combine in [GridCombine::TwoStage, GridCombine::LastWorkgroup] {
        for op in ARGS {
            let p = build(
                &row_major_rank_three_spec(op, combine),
                &target,
                KernelTier::Default,
            )
            .unwrap_or_else(|e| panic!("{op:?} {combine:?}: {e}"));
            validate(&p, &target).unwrap_or_else(|e| panic!("{op:?} {combine:?}: {e:?}"));
        }
    }
    for op in ARGS {
        let p = build(
            &row_major_rank_three_spec(op, GridCombine::TwoStage),
            &target,
            KernelTier::Default,
        )
        .expect("builds");
        for (rows, cols, depth) in [(2u64, 3u64, 4u64), (1, 1, 7), (3, 5, 2)] {
            let n = usize::try_from(rows * cols * depth).unwrap();
            let (rows, cols, depth) = (
                usize::try_from(rows).unwrap(),
                usize::try_from(cols).unwrap(),
                usize::try_from(depth).unwrap(),
            );
            let mut nans = tied(3, n);
            for at in (0..n).step_by(7) {
                nans[at] = f32::NAN;
            }
            let zeros: Vec<f32> = (0..n)
                .map(|i| if i % 3 == 0 { -0.0 } else { 0.0 })
                .collect();
            for values in [tied(1, n), tied(2, n), nans, vec![f32::NAN; n], zeros] {
                let mut m = Memory::new()
                    .with_buffer("x", Buffer::from_f32(&values))
                    .with_buffer("out", Buffer::zeroed(ScalarType::I32, 5))
                    .with_extent("x", 0, u64::try_from(rows).unwrap())
                    .with_extent("x", 1, u64::try_from(cols).unwrap())
                    .with_extent("x", 2, u64::try_from(depth).unwrap());
                run(&p, &mut m).unwrap_or_else(|e| panic!("{op:?} {rows}x{cols}x{depth}: {e}"));
                let winner = defined_ordered(op, &values, GRID_FOLD_PARTIALS)
                    .expect("an ordered reference")
                    .coordinates[0];
                let flat = usize::try_from(winner).unwrap();
                let cells = m.buffer("out").unwrap().i32s();
                assert_eq!(cells[0], 0, "{op:?}: the base is untouched");
                assert_eq!(
                    cells[1],
                    i32::try_from(flat / (cols * depth)).unwrap(),
                    "{op:?} {rows}x{cols}x{depth}: first axis of flat winner {flat}"
                );
                assert_eq!(
                    cells[2],
                    i32::try_from((flat / depth) % cols).unwrap(),
                    "{op:?} {rows}x{cols}x{depth}: second axis of flat winner {flat}"
                );
                assert_eq!(
                    cells[3],
                    i32::try_from(flat % depth).unwrap(),
                    "{op:?} {rows}x{cols}x{depth}: third axis of flat winner {flat}"
                );
            }
        }
    }
}

/// A coordinate tuple is only a form the builder takes for an arg reduction of
/// rank two or more stored at a constant index.
#[test]
fn a_coordinate_tuple_is_refused_by_name_outside_the_arg_form() {
    let target = Target::metal();
    let refused = |s: &GridReduceSpec| {
        let error = build(s, &target, KernelTier::Default)
            .unwrap_err()
            .to_string();
        assert!(error.contains("coordinate tuple"), "{error}");
    };
    let mut not_arg = spec(FoldOp::Max, Determinism::Bounded, GridCombine::TwoStage);
    not_arg.arg_coords = ArgCoords::RowMajor { rank: 2 };
    refused(&not_arg);
    for rank in [0, 1] {
        let mut rank_one = arg_spec(FoldOp::ArgMax, GridCombine::TwoStage);
        rank_one.arg_coords = ArgCoords::RowMajor { rank };
        refused(&rank_one);
    }
    let mut computed = arg_spec(FoldOp::ArgMax, GridCombine::TwoStage);
    computed.arg_coords = ArgCoords::RowMajor { rank: 2 };
    computed.out_index = OutIndex::Param {
        name: "slot".into(),
        ty: ScalarType::I32,
        count: Size::lit(4),
        proven: false,
    };
    refused(&computed);
    let mut scratch = arg_spec(FoldOp::ArgMax, GridCombine::TwoStage);
    scratch.arg_coords = ArgCoords::RowMajor { rank: 2 };
    scratch.out_index = OutIndex::Scratch;
    refused(&scratch);
}

fn slotted(proven: bool) -> Program {
    let mut s = spec(
        FoldOp::Sum,
        Determinism::Deterministic,
        GridCombine::TwoStage,
    );
    s.out_index = radix_kir_lower::grid_reduce::OutIndex::Param {
        name: "slot".into(),
        ty: ScalarType::I32,
        count: Size::lit(4),
        proven,
    };
    let target = Target::metal();
    let p = build(&s, &target, KernelTier::Default).expect("builds");
    validate(&p, &target).expect("validates");
    p
}

/// A result stored at an index the call passes: the cell it names holds the
/// total and no other cell is touched.
#[test]
fn unsafe_gpu_grid_reduce_omits_only_the_destination_bounds_guard() {
    let mut s = spec(
        FoldOp::Sum,
        Determinism::Deterministic,
        GridCombine::TwoStage,
    );
    s.out_index = OutIndex::Param {
        name: "slot".into(),
        ty: ScalarType::I32,
        count: Size::lit(4),
        proven: false,
    };
    let metal = build(&s, &Target::metal(), KernelTier::Unsafe).expect("unsafe GPU reduction");
    assert!(
        metal
            .stages
            .iter()
            .all(|stage| { !has_bounds_fault(&stage.kernel().expect("kernel stage").body) })
    );
    let default = build(&s, &Target::metal(), KernelTier::Default).expect("default reduction");
    assert!(
        default
            .stages
            .iter()
            .any(|stage| { has_bounds_fault(&stage.kernel().expect("kernel stage").body) })
    );
    let cpu = build(&s, &Target::cranelift(), KernelTier::Unsafe).expect("CPU reduction");
    assert!(
        cpu.stages
            .iter()
            .any(|stage| { has_bounds_fault(&stage.kernel().expect("kernel stage").body) })
    );
}

#[test]
fn a_result_stores_at_the_index_the_call_passes() {
    let p = slotted(false);
    for slot in 0..4 {
        let mut m = memory(&[1.0, 2.0, 3.0, 4.5], 2, 2)
            .with_scalar("slot", radix_kir_oracle::Value::Int(slot));
        let ran = run(&p, &mut m).expect("runs");
        assert!(ran.fault.is_none());
        let cells = m.buffer("out").unwrap().f32s();
        for (index, cell) in cells.iter().enumerate() {
            let want = if index as i128 == slot { 10.5 } else { 0.0 };
            assert_eq!(*cell, want, "slot {slot} cell {index}");
        }
    }
}

/// An index outside the destination is a fatal bounds fault whose detail is
/// the index, and nothing is stored; an index proven in range carries no check.
#[test]
fn an_index_outside_the_destination_is_a_fatal_bounds_fault_unless_proven() {
    let p = slotted(false);
    assert!(
        p.stages
            .iter()
            .any(|stage| stage.kernel().expect("kernel stage").faults())
    );
    for slot in [-1, 4, 9] {
        let mut m = memory(&[1.0, 2.0, 3.0, 4.5], 2, 2)
            .with_scalar("slot", radix_kir_oracle::Value::Int(slot));
        let ran = run(&p, &mut m).expect("runs");
        let report = ran.fault.expect("an index outside the destination faults");
        assert!(
            matches!(
                report.kind,
                radix_kir_oracle::FaultKind::Explicit { code, detail: Some(radix_kir_oracle::Value::Int(detail)) }
                    if code == radix_kir::FAULT_FATAL_BOUNDS && detail == slot
            ),
            "{slot}: {report:?}"
        );
        assert_eq!(
            m.buffer("out").unwrap().f32s(),
            [0.0; 4],
            "nothing is stored"
        );
    }
    let proven = slotted(true);
    assert!(
        proven
            .stages
            .iter()
            .all(|stage| !stage.kernel().expect("kernel stage").faults()),
        "a proven index carries no bounds check"
    );
}

#[test]
fn branch_terms_faulting_lanes_keep_lowest_index() {
    use radix_kir::ir::FaultRecord;
    let mut s = spec(
        FoldOp::Sum,
        Determinism::Deterministic,
        GridCombine::TwoStage,
    );
    let mut term = row_term();
    term.block.push(Stmt::If {
        cond: lt(radix_kir::Expr::Var(term.element), lit_f32(0.0)),
        then_block: vec![Stmt::Fault(FaultRecord {
            code: radix_kir::FAULT_FATAL_ARITHMETIC,
            detail: None,
        })],
        else_block: vec![],
    });
    s.term = Some(term);
    let target = Target::metal();
    let p = build(&s, &target, KernelTier::Default).unwrap();
    validate(&p, &target).unwrap();
    assert_eq!(p.stages.len(), 3);
    assert!(p.scratch.iter().any(|scratch| scratch.name == "terms"));
    let mut terms_only = p.clone();
    terms_only.stages.truncate(1);
    let mut m = memory(&[1.0, -1.0, 2.0, -3.0], 1, 4);
    let report = run(&terms_only, &mut m)
        .unwrap()
        .fault
        .expect("branch faults");
    assert_eq!(report.lane, 1);
    assert!(
        matches!(report.kind, radix_kir_oracle::FaultKind::Explicit { code, .. } if code == radix_kir::FAULT_FATAL_ARITHMETIC)
    );
}

#[test]
fn branch_terms_nested_reassignment_fuses_and_matches_oracle() {
    let target = Target::metal();
    let mut s = spec(
        FoldOp::Sum,
        Determinism::Deterministic,
        GridCombine::TwoStage,
    );
    let mut term = row_term();
    let x = VarId(TERM_VAR_BASE + 30);
    let element = radix_kir::Expr::Var(term.element);
    term.block = vec![
        Stmt::Var {
            var: x,
            ty: radix_kir::Type::Scalar(ScalarType::F32),
        },
        Stmt::Assign {
            var: x,
            value: element.clone(),
        },
        Stmt::If {
            cond: lt(element.clone(), lit_f32(0.0)),
            then_block: vec![Stmt::Assign {
                var: x,
                value: mul(element.clone(), lit_f32(2.0)),
            }],
            else_block: vec![Stmt::If {
                cond: lt(element.clone(), lit_f32(3.0)),
                then_block: vec![Stmt::Assign {
                    var: x,
                    value: lit_f32(10.0),
                }],
                else_block: vec![],
            }],
        },
    ];
    term.value = radix_kir::Expr::Var(x);
    s.term = Some(term.clone());
    let p = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(p.stages.len(), 2);
    assert!(p.scratch.iter().all(|scratch| scratch.name != "terms"));
    validate(&p, &target).unwrap();
    // An unreachable explicit fault forces the same term through the stage.
    term.block.push(Stmt::If {
        cond: lt(lit_f32(0.0), lit_f32(-1.0)),
        then_block: vec![Stmt::Fault(radix_kir::ir::FaultRecord {
            code: radix_kir::FAULT_FATAL_ARITHMETIC,
            detail: None,
        })],
        else_block: vec![],
    });
    s.term = Some(term);
    let staged = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(staged.stages.len(), 3);
    validate(&staged, &target).unwrap();
    let mut m = memory(&[-2.0, 1.0, 3.0, -1.0], 2, 2);
    let mut reference = m.clone();
    run(&p, &mut m).unwrap();
    run(&staged, &mut reference).unwrap();
    assert_eq!(out_of(&m), 7.0);
    assert_eq!(out_of(&m).to_bits(), out_of(&reference).to_bits());
}

#[test]
fn branch_terms_unproved_stay_staged_and_over_budget_compute_in_stage_one() {
    use radix_kir::build::expr::{div, lit_int};
    let target = Target::metal();
    let mut s = spec(
        FoldOp::Sum,
        Determinism::Deterministic,
        GridCombine::TwoStage,
    );
    let mut term = row_term();
    let x = VarId(TERM_VAR_BASE + 30);
    term.block.push(Stmt::If {
        cond: lt(radix_kir::Expr::Var(term.element), lit_f32(0.0)),
        then_block: vec![Stmt::Let {
            var: x,
            value: div(lit_int(ScalarType::I64, 1), lit_int(ScalarType::I64, 0)),
        }],
        else_block: vec![],
    });
    s.term = Some(term.clone());
    let p = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(p.stages.len(), 3);
    assert!(p.stages[0].kernel().unwrap().name.ends_with(".terms"));
    validate(&p, &target).unwrap();

    term.block.clear();
    term.block.push(Stmt::Var {
        var: x,
        ty: radix_kir::Type::Scalar(ScalarType::F32),
    });
    term.block.push(Stmt::Assign {
        var: x,
        value: radix_kir::Expr::Var(term.element),
    });
    for _ in 0..20 {
        term.block.push(Stmt::Assign {
            var: x,
            value: mul(radix_kir::Expr::Var(x), radix_kir::Expr::Var(x)),
        });
    }
    term.value = radix_kir::Expr::Var(x);
    s.term = Some(term);
    let p = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(p.stages.len(), 2);
    assert!(!p.stages[0].kernel().unwrap().name.ends_with(".terms"));
    validate(&p, &target).unwrap();
}

/// An integer fold fuses a capture-free term of wrapping and bitwise forms,
/// branches and reassignment included: no `terms` scratch, and the fused and
/// staged forms total exactly. A checked add faults on overflow, so its term
/// keeps the stage.
#[test]
fn integer_terms_fuse_wrap_and_bitwise_forms_and_match_the_staged_stage() {
    use radix_kir::build::expr::{bit_xor, lit_int};
    use radix_kir::ir::ArithOp;
    let wrap_add = |a, b| radix_kir::Expr::arith(ArithOp::WrapAdd, a, b);
    let target = Target::metal();
    let mut s = int_spec(
        FoldOp::Sum,
        ScalarType::I32,
        ScalarType::I64,
        radix_kir::ir::StorePolicy::Plain,
    );
    let element = VarId(TERM_VAR_BASE + 2);
    let x = VarId(TERM_VAR_BASE + 30);
    let term = |body: Stmt| -> TermStage {
        TermStage {
            value: radix_kir::Expr::Var(x),
            coords: vec![VarId(TERM_VAR_BASE), VarId(TERM_VAR_BASE + 1)],
            element,
            element_scalar: ScalarType::I64,
            element_lanes: 1,
            block: vec![
                Stmt::Var {
                    var: x,
                    ty: radix_kir::Type::Scalar(ScalarType::I64),
                },
                body,
                Stmt::If {
                    cond: lt(radix_kir::Expr::Var(element), lit_int(ScalarType::I64, 0)),
                    then_block: vec![Stmt::Assign {
                        var: x,
                        value: bit_xor(radix_kir::Expr::Var(element), lit_int(ScalarType::I64, 3)),
                    }],
                    else_block: vec![],
                },
            ],
            value_scalar: ScalarType::I64,
            captures: Vec::new(),
        }
    };
    let wrapping = term(Stmt::Assign {
        var: x,
        value: wrap_add(radix_kir::Expr::Var(element), lit_int(ScalarType::I64, 1)),
    });
    s.term = Some(wrapping.clone());
    let p = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(
        p.stages.len(),
        2,
        "the fused integer term has no terms stage"
    );
    assert!(p.scratch.iter().all(|scratch| scratch.name != "terms"));
    validate(&p, &target).unwrap();
    // An unreachable explicit fault forces the same term through the stage.
    let mut faulting = wrapping;
    faulting.block.push(Stmt::If {
        cond: lt(lit_int(ScalarType::I64, 0), lit_int(ScalarType::I64, -1)),
        then_block: vec![Stmt::Fault(radix_kir::ir::FaultRecord {
            code: radix_kir::FAULT_FATAL_ARITHMETIC,
            detail: None,
        })],
        else_block: vec![],
    });
    s.term = Some(faulting);
    let staged = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(staged.stages.len(), 3);
    assert!(staged.scratch.iter().any(|scratch| scratch.name == "terms"));
    validate(&staged, &target).unwrap();
    let values: Vec<i64> = vec![3, -7, 5, 11];
    let terms: Vec<i64> = values
        .iter()
        .map(|v| if *v < 0 { v ^ 3 } else { v.wrapping_add(1) })
        .collect();
    let mut m = int_memory(ScalarType::I32, ScalarType::I64, &values, 1, 4);
    let mut reference = m.clone();
    run(&p, &mut m).unwrap();
    run(&staged, &mut reference).unwrap();
    assert_eq!(
        int_cell(m.buffer("out").unwrap(), 1),
        int_reference(FoldOp::Sum, &terms)
    );
    assert_eq!(
        int_cell(m.buffer("out").unwrap(), 1),
        int_cell(reference.buffer("out").unwrap(), 1)
    );

    // A checked add faults on overflow: the same term keeps the stage.
    let checked = term(Stmt::Assign {
        var: x,
        value: add(radix_kir::Expr::Var(element), lit_int(ScalarType::I64, 1)),
    });
    s.term = Some(checked);
    let p = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(
        p.stages.len(),
        3,
        "a checked integer add keeps the terms stage"
    );
    assert!(p.scratch.iter().any(|scratch| scratch.name == "terms"));
    validate(&p, &target).unwrap();
}

/// A `d64` sum fuses a pure `i64` mantissa term into its two word folds: no
/// `terms` scratch, and the fused and staged mantissas total exactly.
#[test]
fn a_d64_sum_fuses_a_pure_mantissa_term() {
    use radix_kir::build::expr::lit_int;
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
    let mut s = d64_sum_spec();
    let element = VarId(TERM_VAR_BASE + 2);
    let mut term = TermStage {
        value: radix_kir::Expr::arith(
            ArithOp::WrapAdd,
            radix_kir::Expr::Var(element),
            lit_int(ScalarType::I64, 1),
        ),
        coords: vec![VarId(TERM_VAR_BASE), VarId(TERM_VAR_BASE + 1)],
        element,
        element_scalar: ScalarType::I64,
        element_lanes: 1,
        block: Vec::new(),
        value_scalar: ScalarType::I64,
        captures: Vec::new(),
    };
    s.term = Some(term.clone());
    let p = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(
        p.stages.len(),
        2,
        "the fused mantissa term has no terms stage"
    );
    assert!(p.scratch.iter().all(|scratch| scratch.name != "terms"));
    validate(&p, &target).unwrap();
    // An unreachable explicit fault forces the same term through the stage.
    term.block.push(Stmt::If {
        cond: lt(lit_int(ScalarType::I64, 0), lit_int(ScalarType::I64, -1)),
        then_block: vec![Stmt::Fault(radix_kir::ir::FaultRecord {
            code: radix_kir::FAULT_FATAL_ARITHMETIC,
            detail: None,
        })],
        else_block: vec![],
    });
    s.term = Some(term);
    let staged = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(staged.stages.len(), 3);
    assert!(staged.scratch.iter().any(|scratch| scratch.name == "terms"));
    validate(&staged, &target).unwrap();
    let values: Vec<i64> = vec![1, 2, 4];
    let mut m = int_memory(ScalarType::I64, ScalarType::I64, &values, 1, 3);
    let mut reference = m.clone();
    run(&p, &mut m).unwrap();
    run(&staged, &mut reference).unwrap();
    // Each mantissa is its element plus one: 2 + 3 + 5.
    assert_eq!(int_cell(m.buffer("out").unwrap(), 1), 10);
    assert_eq!(
        int_cell(m.buffer("out").unwrap(), 1),
        int_cell(reference.buffer("out").unwrap(), 1)
    );
}

#[test]
fn safe_arithmetic_terms_literal_fusion_matches_staged() {
    use radix_kir::build::expr::lit_int;
    use radix_kir::ir::{ArithOp, FaultRecord};
    let target = Target::metal();
    let mut s = int_spec(
        FoldOp::Sum,
        ScalarType::I32,
        ScalarType::I64,
        radix_kir::ir::StorePolicy::Plain,
    );
    for op in [
        ArithOp::Add,
        ArithOp::Sub,
        ArithOp::Mul,
        ArithOp::Div,
        ArithOp::Rem,
    ] {
        let term = TermStage {
            value: radix_kir::Expr::arith(
                op,
                lit_int(ScalarType::I64, 12),
                lit_int(ScalarType::I64, 3),
            ),
            coords: vec![VarId(TERM_VAR_BASE), VarId(TERM_VAR_BASE + 1)],
            element: VarId(TERM_VAR_BASE + 2),
            element_scalar: ScalarType::I64,
            element_lanes: 1,
            block: vec![],
            value_scalar: ScalarType::I64,
            captures: vec![],
        };
        s.term = Some(term.clone());
        let fused = build(&s, &target, KernelTier::Default).unwrap();
        assert_eq!(fused.stages.len(), 2);
        assert!(fused.scratch.iter().all(|scratch| scratch.name != "terms"));
        validate(&fused, &target).unwrap();
        let mut staged_term = term;
        staged_term.block.push(Stmt::If {
            cond: lt(lit_int(ScalarType::I64, 0), lit_int(ScalarType::I64, -1)),
            then_block: vec![Stmt::Fault(FaultRecord {
                code: radix_kir::FAULT_FATAL_ARITHMETIC,
                detail: None,
            })],
            else_block: vec![],
        });
        s.term = Some(staged_term);
        let staged = build(&s, &target, KernelTier::Default).unwrap();
        assert_eq!(staged.stages.len(), 3);
        validate(&staged, &target).unwrap();
        let mut actual = int_memory(ScalarType::I32, ScalarType::I64, &[1, 2, 3, 4], 1, 4);
        let mut expected = actual.clone();
        run(&fused, &mut actual).unwrap();
        run(&staged, &mut expected).unwrap();
        assert_eq!(
            int_cell(actual.buffer("out").unwrap(), 1),
            int_cell(expected.buffer("out").unwrap(), 1)
        );
    }
}

#[test]
fn safe_arithmetic_terms_bound_branch_ranges_and_fallback() {
    use radix_kir::build::expr::lit_int;
    use radix_kir::ir::{ArithOp, FaultRecord};
    let target = Target::metal();
    let mut s = int_spec(
        FoldOp::Sum,
        ScalarType::I32,
        ScalarType::I64,
        radix_kir::ir::StorePolicy::Plain,
    );
    let local = VarId(TERM_VAR_BASE + 10);
    let element = VarId(TERM_VAR_BASE + 2);
    let select = radix_kir::Expr::Select {
        cond: Box::new(lt(
            radix_kir::Expr::Var(element),
            lit_int(ScalarType::I64, 0),
        )),
        then: Box::new(lit_int(ScalarType::I64, -9)),
        otherwise: Box::new(lit_int(ScalarType::I64, 12)),
    };
    let term = TermStage {
        value: radix_kir::Expr::arith(
            ArithOp::Div,
            radix_kir::Expr::arith(
                ArithOp::Mul,
                radix_kir::Expr::Var(local),
                lit_int(ScalarType::I64, 2),
            ),
            radix_kir::Expr::Select {
                cond: Box::new(lt(
                    radix_kir::Expr::Var(element),
                    lit_int(ScalarType::I64, 0),
                )),
                then: Box::new(lit_int(ScalarType::I64, 2)),
                otherwise: Box::new(lit_int(ScalarType::I64, 3)),
            },
        ),
        coords: vec![VarId(TERM_VAR_BASE), VarId(TERM_VAR_BASE + 1)],
        element,
        element_scalar: ScalarType::I64,
        element_lanes: 1,
        block: vec![Stmt::Let {
            var: local,
            value: select,
        }],
        value_scalar: ScalarType::I64,
        captures: vec![],
    };
    s.term = Some(term.clone());
    let fused = build(&s, &target, KernelTier::Default).unwrap();
    validate(&fused, &target).unwrap();
    assert_eq!(fused.stages.len(), 2);
    assert!(fused.scratch.iter().all(|x| x.name != "terms"));
    let mut staged_term = term.clone();
    staged_term.block.push(Stmt::If {
        cond: lt(lit_int(ScalarType::I64, 0), lit_int(ScalarType::I64, -1)),
        then_block: vec![Stmt::Fault(FaultRecord {
            code: radix_kir::FAULT_FATAL_ARITHMETIC,
            detail: None,
        })],
        else_block: vec![],
    });
    s.term = Some(staged_term);
    let staged = build(&s, &target, KernelTier::Default).unwrap();
    validate(&staged, &target).unwrap();
    assert_eq!(staged.stages.len(), 3);
    let mut actual = int_memory(ScalarType::I32, ScalarType::I64, &[-1, 2, -3, 4], 1, 4);
    let mut expected = actual.clone();
    run(&fused, &mut actual).unwrap();
    run(&staged, &mut expected).unwrap();
    assert_eq!(
        int_cell(actual.buffer("out").unwrap(), 1),
        int_cell(expected.buffer("out").unwrap(), 1)
    );

    let mut negative = term.clone();
    if let radix_kir::Expr::Arith(_, _, divisor) = &mut negative.value {
        *divisor = Box::new(radix_kir::Expr::Select {
            cond: Box::new(lt(
                radix_kir::Expr::Var(element),
                lit_int(ScalarType::I64, 0),
            )),
            then: Box::new(lit_int(ScalarType::I64, -2)),
            otherwise: Box::new(lit_int(ScalarType::I64, -3)),
        });
    } else {
        panic!("expected division");
    }
    s.term = Some(negative.clone());
    let fused_negative = build(&s, &target, KernelTier::Default).unwrap();
    validate(&fused_negative, &target).unwrap();
    assert_eq!(fused_negative.stages.len(), 2);
    negative.block.push(Stmt::If {
        cond: lt(lit_int(ScalarType::I64, 0), lit_int(ScalarType::I64, -1)),
        then_block: vec![Stmt::Fault(FaultRecord {
            code: radix_kir::FAULT_FATAL_ARITHMETIC,
            detail: None,
        })],
        else_block: vec![],
    });
    s.term = Some(negative);
    let staged_negative = build(&s, &target, KernelTier::Default).unwrap();
    let mut actual = int_memory(ScalarType::I32, ScalarType::I64, &[-1, 2, -3, 4], 1, 4);
    let mut expected = actual.clone();
    run(&fused_negative, &mut actual).unwrap();
    run(&staged_negative, &mut expected).unwrap();
    assert_eq!(
        int_cell(actual.buffer("out").unwrap(), 1),
        int_cell(expected.buffer("out").unwrap(), 1)
    );

    // Exercise a non-constant, negative divisor interval and floor remainder.
    let mut remainder = term.clone();
    remainder.value = radix_kir::Expr::arith(
        ArithOp::Rem,
        radix_kir::Expr::Var(local),
        radix_kir::Expr::Select {
            cond: Box::new(lt(
                radix_kir::Expr::Var(element),
                lit_int(ScalarType::I64, 0),
            )),
            then: Box::new(lit_int(ScalarType::I64, -2)),
            otherwise: Box::new(lit_int(ScalarType::I64, -5)),
        },
    );
    s.term = Some(remainder.clone());
    let fused_remainder = build(&s, &target, KernelTier::Default).unwrap();
    validate(&fused_remainder, &target).unwrap();
    assert_eq!(fused_remainder.stages.len(), 2);
    assert!(fused_remainder.scratch.iter().all(|x| x.name != "terms"));
    remainder.block.push(Stmt::If {
        cond: lt(lit_int(ScalarType::I64, 0), lit_int(ScalarType::I64, -1)),
        then_block: vec![Stmt::Fault(FaultRecord {
            code: radix_kir::FAULT_FATAL_ARITHMETIC,
            detail: None,
        })],
        else_block: vec![],
    });
    s.term = Some(remainder);
    let staged_remainder = build(&s, &target, KernelTier::Default).unwrap();
    validate(&staged_remainder, &target).unwrap();
    assert_eq!(staged_remainder.stages.len(), 3);
    let mut actual = int_memory(ScalarType::I32, ScalarType::I64, &[-1, 2, -3, 4], 1, 4);
    let mut expected = actual.clone();
    run(&fused_remainder, &mut actual).unwrap();
    run(&staged_remainder, &mut expected).unwrap();
    assert_eq!(
        int_cell(actual.buffer("out").unwrap(), 1),
        int_cell(expected.buffer("out").unwrap(), 1)
    );

    for (op, rhs) in [
        (ArithOp::Div, 0),
        (ArithOp::Rem, 0),
        (ArithOp::Add, i64::MAX as i128),
    ] {
        let mut unsafe_term = term.clone();
        unsafe_term.value = radix_kir::Expr::arith(
            op,
            radix_kir::Expr::Var(local),
            lit_int(ScalarType::I64, rhs),
        );
        s.term = Some(unsafe_term);
        let staged = build(&s, &target, KernelTier::Default).unwrap();
        validate(&staged, &target).unwrap();
        assert_eq!(staged.stages.len(), 3);
        assert!(staged.scratch.iter().any(|x| x.name == "terms"));
    }
    let mut unused = term;
    unused.block.push(Stmt::Let {
        var: VarId(TERM_VAR_BASE + 11),
        value: radix_kir::Expr::arith(
            ArithOp::Div,
            lit_int(ScalarType::I64, 1),
            lit_int(ScalarType::I64, 0),
        ),
    });
    s.term = Some(unused);
    let staged = build(&s, &target, KernelTier::Default).unwrap();
    assert_eq!(staged.stages.len(), 3);
    assert!(staged.scratch.iter().any(|x| x.name == "terms"));
}

#[test]
fn safe_arithmetic_terms_possible_faults_keep_lowest_lane() {
    use radix_kir::build::expr::lit_int;
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
    for op in [ArithOp::Div, ArithOp::Rem, ArithOp::Mul] {
        let mut s = int_spec(
            FoldOp::Sum,
            ScalarType::I32,
            ScalarType::I64,
            radix_kir::ir::StorePolicy::Plain,
        );
        let element = VarId(TERM_VAR_BASE + 2);
        let (value, values) = if matches!(op, ArithOp::Div | ArithOp::Rem) {
            (
                radix_kir::Expr::arith(
                    op,
                    lit_int(ScalarType::I64, 12),
                    radix_kir::Expr::Var(element),
                ),
                vec![1, 0, 0],
            )
        } else {
            (
                radix_kir::Expr::arith(
                    op,
                    lit_int(ScalarType::I64, i64::MAX as i128),
                    radix_kir::Expr::Var(element),
                ),
                vec![1, 3, 3],
            )
        };
        s.term = Some(TermStage {
            value,
            coords: vec![VarId(TERM_VAR_BASE), VarId(TERM_VAR_BASE + 1)],
            element,
            element_scalar: ScalarType::I64,
            element_lanes: 1,
            block: vec![],
            value_scalar: ScalarType::I64,
            captures: vec![],
        });
        let mut program = build(&s, &target, KernelTier::Default).unwrap();
        validate(&program, &target).unwrap();
        assert_eq!(program.stages.len(), 3);
        program.stages.truncate(1);
        let mut memory = int_memory(ScalarType::I32, ScalarType::I64, &values, 1, 3);
        let fault = run(&program, &mut memory).unwrap().fault.expect("fault");
        assert_eq!(fault.lane, 1);
    }
}

/// Typed integer operands of any width, element-lane ranges and unsigned fold
/// bounds: divisions and sums over them fuse and match the staged bits, with
/// values above `i64` inside the `u64` fold's range. A value the interval
/// proof bounds outside the fold type's range, a word form under a `u64` fold,
/// or a narrowing element conversion keeps the element-indexed stage, so its
/// faults stay lowest-element.
#[test]
fn safe_arithmetic_terms_typed_widths_element_lanes_and_unsigned_bounds() {
    use radix_kir::build::expr::lit_int;
    use radix_kir::ir::ArithOp;
    let target = Target::metal();
    let coords = vec![VarId(TERM_VAR_BASE), VarId(TERM_VAR_BASE + 1)];
    let element = VarId(TERM_VAR_BASE + 2);
    let term_of =
        |value: radix_kir::Expr, element_scalar: ScalarType, value_scalar: ScalarType| TermStage {
            value,
            coords: coords.clone(),
            element,
            element_scalar,
            element_lanes: 1,
            block: vec![],
            value_scalar,
            captures: vec![],
        };
    // The fused form and the same term forced through the stage (an
    // unreachable fault) agree with each other and with the expected fold.
    let parity = |s: &GridReduceSpec, term: TermStage, values: &[i64], expected: i128| {
        let mut fused_spec = s.clone();
        fused_spec.term = Some(term.clone());
        let fused = build(&fused_spec, &target, KernelTier::Default).unwrap();
        validate(&fused, &target).unwrap();
        assert_eq!(fused.stages.len(), 2, "the typed term fuses");
        assert!(fused.scratch.iter().all(|scratch| scratch.name != "terms"));
        let mut staged_spec = s.clone();
        staged_spec.term = Some(term);
        staged_spec.term.as_mut().unwrap().block.push(Stmt::If {
            cond: lt(lit_int(ScalarType::I64, 0), lit_int(ScalarType::I64, -1)),
            then_block: vec![Stmt::Fault(radix_kir::ir::FaultRecord {
                code: radix_kir::FAULT_FATAL_ARITHMETIC,
                detail: None,
            })],
            else_block: vec![],
        });
        let staged = build(&staged_spec, &target, KernelTier::Default).unwrap();
        validate(&staged, &target).unwrap();
        assert_eq!(staged.stages.len(), 3);
        let mut actual = int_memory(s.elem, s.output_elem, values, 1, values.len() as u64);
        let mut reference = actual.clone();
        run(&fused, &mut actual).unwrap();
        run(&staged, &mut reference).unwrap();
        assert_eq!(int_cell(actual.buffer("out").unwrap(), 1), expected);
        assert_eq!(
            int_cell(actual.buffer("out").unwrap(), 1),
            int_cell(reference.buffer("out").unwrap(), 1)
        );
    };
    // A `u64` division whose result sits above `i64` but inside the fold's
    // range, over typed constants.
    let s = int_spec(
        FoldOp::Max,
        ScalarType::U32,
        ScalarType::U64,
        radix_kir::ir::StorePolicy::Plain,
    );
    parity(
        &s,
        term_of(
            radix_kir::Expr::arith(
                ArithOp::Div,
                lit_int(ScalarType::U64, u64::MAX as i128),
                lit_int(ScalarType::U64, 1),
            ),
            ScalarType::U32,
            ScalarType::U64,
        ),
        &[1, 2, 3],
        u64::MAX as i128,
    );
    // An `i32`-typed division, folded in `i64`.
    let s = int_spec(
        FoldOp::Sum,
        ScalarType::I32,
        ScalarType::I64,
        radix_kir::ir::StorePolicy::Plain,
    );
    parity(
        &s,
        term_of(
            radix_kir::Expr::arith(
                ArithOp::Div,
                lit_int(ScalarType::I32, 12),
                lit_int(ScalarType::I32, 4),
            ),
            ScalarType::I32,
            ScalarType::I32,
        ),
        &[1, 2, 3],
        9,
    );
    // The element lane carries its type's range: a floor division of every
    // `i64` element by two is provably inside the fold's range.
    let s = int_spec(
        FoldOp::Sum,
        ScalarType::I64,
        ScalarType::I64,
        radix_kir::ir::StorePolicy::Plain,
    );
    parity(
        &s,
        term_of(
            radix_kir::Expr::arith(
                ArithOp::Div,
                radix_kir::Expr::Var(element),
                lit_int(ScalarType::I64, 2),
            ),
            ScalarType::I64,
            ScalarType::I64,
        ),
        &[-4, 7, 10],
        6,
    );
    // A value the proof bounds outside the fold type's range keeps the
    // element-indexed stage: its store faults at the lowest faulting element,
    // not at a fold lane.
    let staged_shape = |mut s: GridReduceSpec, term: TermStage| {
        s.term = Some(term);
        let staged = build(&s, &target, KernelTier::Default).unwrap();
        validate(&staged, &target).unwrap();
        assert_eq!(staged.stages.len(), 3);
        assert!(staged.scratch.iter().any(|scratch| scratch.name == "terms"));
    };
    let s = int_spec(
        FoldOp::Sum,
        ScalarType::U32,
        ScalarType::U64,
        radix_kir::ir::StorePolicy::Plain,
    );
    staged_shape(
        s,
        term_of(
            radix_kir::Expr::arith(
                ArithOp::Div,
                lit_int(ScalarType::I64, -12),
                lit_int(ScalarType::I64, 3),
            ),
            ScalarType::U32,
            ScalarType::U64,
        ),
    );
    // A word form under a `u64` fold has no interval and may be negative: it
    // does not fuse into the fold's element (the statement-fused form keeps
    // the `terms` scratch).
    let s = int_spec(
        FoldOp::Sum,
        ScalarType::U64,
        ScalarType::U64,
        radix_kir::ir::StorePolicy::Plain,
    );
    let mut word = s.clone();
    word.term = Some(term_of(
        radix_kir::Expr::arith(
            ArithOp::WrapAdd,
            radix_kir::Expr::Var(element),
            lit_int(ScalarType::U64, 1),
        ),
        ScalarType::U64,
        ScalarType::U64,
    ));
    let word_form = build(&word, &target, KernelTier::Default).unwrap();
    validate(&word_form, &target).unwrap();
    assert_eq!(word_form.stages.len(), 2);
    assert!(
        word_form
            .scratch
            .iter()
            .any(|scratch| scratch.name == "terms")
    );
    // A narrowing element conversion can fault in the fold: the term keeps
    // the stage whatever its value.
    let s = int_spec(
        FoldOp::Sum,
        ScalarType::I64,
        ScalarType::I64,
        radix_kir::ir::StorePolicy::Plain,
    );
    staged_shape(
        s,
        term_of(
            radix_kir::Expr::arith(
                ArithOp::Div,
                radix_kir::Expr::Var(element),
                lit_int(ScalarType::I64, 2),
            ),
            ScalarType::I32,
            ScalarType::I64,
        ),
    );
}
