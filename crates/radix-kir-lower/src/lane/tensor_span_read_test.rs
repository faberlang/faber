//! Read windows of split shifted tensors: what each partition may read is
//! derived from the edge-mapped coordinates and proven by validation.
use super::*;

fn lowered(
    shape: ShiftFixtureShape,
    policy: radix_mir::MirBuiltinEdgePolicy,
    offset: &[i64],
) -> radix_kir::Program {
    let (function, signature, types) = whole_tensor_shift_diff_fixture(shape, policy, offset, None);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "shift_span",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 2,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_spanned_tensor_kernel_with_provenance(
        &kernel,
        None,
        &CollectionKernelPlan::Elementwise,
        &Target::nvptx_sm80(),
        KernelTier::Relaxed,
        Determinism::Bounded,
    )
    .unwrap()
    .program
}

fn reads(program: &radix_kir::Program) -> &[radix_kir::program::ReadWindow] {
    match &program.stages[0].span {
        StageSpan::SplitLanes { reads, .. } => reads,
        other => panic!("{other:?}"),
    }
}

/// The cells of `input` a partition writing cells `[start, end)` reads, by
/// the source's own edge rule, enumerated independently of the lowering.
fn accesses(
    rows: usize,
    cols: usize,
    offset: [i64; 2],
    policy: radix_mir::MirBuiltinEdgePolicy,
    start: usize,
    end: usize,
) -> Vec<usize> {
    (start..end)
        .map(|cell| {
            let row = shifted_coord(cell / cols, rows, offset[0], policy);
            let col = shifted_coord(cell % cols, cols, offset[1], policy);
            row * cols + col
        })
        .collect()
}

fn within(
    relative: &radix_kir::program::RelativeRead,
    first: u64,
    lanes: u64,
    cell: usize,
) -> bool {
    let unit = relative.bytes_per_unit.literal().ok().flatten().unwrap() / 4;
    let before = relative.before_bytes.literal().ok().flatten().unwrap() / 4;
    let after = relative.after_bytes.literal().ok().flatten().unwrap() / 4;
    let low = first * unit - before.min(first * unit);
    let high = (first + lanes) * unit + after;
    (low..=high).contains(&(cell as u64))
}

#[test]
fn clamped_shift_split_states_its_halo_and_covers_every_access() {
    let (rows, cols) = (9usize, 7usize);
    let program = lowered(
        ShiftFixtureShape::Static(&[9, 7]),
        radix_mir::MirBuiltinEdgePolicy::Clamp,
        &[1, -1],
    );
    let [window] = reads(&program) else {
        panic!("{:?}", reads(&program))
    };
    assert_eq!(
        window.target,
        radix_kir::program::WriteTarget::Buffer("b0".to_owned())
    );
    // Cell `c` reads `min(c / 7 + 1, 8) * 7 + max(c % 7 - 1, 0)`: at most
    // one cell before and `7 + 1` cells after the lane's own four.
    let relative = window.relative.clone().expect("a local halo");
    assert_eq!(relative.bytes_per_unit.literal(), Ok(Some(16)));
    assert_eq!(relative.before_bytes.literal(), Ok(Some(4)));
    assert_eq!(relative.after_bytes.literal(), Ok(Some(28)));
    assert_eq!(window.absolute, None);
    let input: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
    for part in 0..8u32 {
        let first = part * 2;
        let (start, end) = ((first * 4) as usize, ((first + 2) * 4).min(63) as usize);
        let read = accesses(
            rows,
            cols,
            [1, -1],
            radix_mir::MirBuiltinEdgePolicy::Clamp,
            start,
            end,
        );
        assert!(
            read.iter()
                .all(|cell| within(&relative, u64::from(first), 2, *cell)),
            "partition {part}"
        );
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, end - start))
            .with_range(super::super::super::LANE_WINDOW, first, first + 2)
            .with_slab_origin("b1", u64::from(first) * 4, 0);
        let run = run(&program, &mut memory).unwrap();
        assert_eq!(run.fault, None);
        let expected: Vec<f32> = read.iter().map(|cell| input[*cell]).collect();
        assert_eq!(
            memory.buffer("b1").unwrap().f32s(),
            expected,
            "partition {part}"
        );
    }
}

#[test]
fn wrapped_row_split_states_the_whole_domain() {
    let (rows, cols) = (9usize, 7usize);
    let program = lowered(
        ShiftFixtureShape::Static(&[9, 7]),
        radix_mir::MirBuiltinEdgePolicy::Wrap,
        &[1, -1],
    );
    let [window] = reads(&program) else {
        panic!("{:?}", reads(&program))
    };
    // A wrapped row reaches row 0 from row 8 and row 8 from row 0: every
    // partition may read any cell, so its window is the whole tensor.
    assert_eq!(window.relative, None);
    assert_eq!(window.absolute, Some((Size::lit(0), Size::lit(252))));
    let input: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
    for part in 0..8u32 {
        let first = part * 2;
        let (start, end) = ((first * 4) as usize, ((first + 2) * 4).min(63) as usize);
        let read = accesses(
            rows,
            cols,
            [1, -1],
            radix_mir::MirBuiltinEdgePolicy::Wrap,
            start,
            end,
        );
        let (_, len) = window.absolute.clone().unwrap();
        assert!(
            read.iter()
                .all(|cell| (*cell as u64) * 4 + 4 <= len.literal().ok().flatten().unwrap())
        );
        let mut memory = Memory::new()
            .with_buffer("b0", Buffer::from_f32(&input))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, end - start))
            .with_range(super::super::super::LANE_WINDOW, first, first + 2)
            .with_slab_origin("b1", u64::from(first) * 4, 0);
        let run = run(&program, &mut memory).unwrap();
        assert_eq!(run.fault, None);
        let expected: Vec<f32> = read.iter().map(|cell| input[*cell]).collect();
        assert_eq!(
            memory.buffer("b1").unwrap().f32s(),
            expected,
            "partition {part}"
        );
    }
}

#[test]
fn unprovable_shift_split_keeps_whole_buffer_reads() {
    // A runtime shape's clamp offset is `d * C` for an unknown `C`, and its
    // guard names the output's extents rather than the base's: no window.
    let program = lowered(
        ShiftFixtureShape::Runtime(2),
        radix_mir::MirBuiltinEdgePolicy::Clamp,
        &[1, -1],
    );
    assert!(matches!(
        program.stages[0].span,
        StageSpan::SplitLanes { .. }
    ));
    assert!(
        reads(&program)
            .iter()
            .all(|window| window.relative.is_none()),
        "{:?}",
        reads(&program)
    );
}

#[test]
fn validation_refuses_a_window_the_loads_do_not_prove() {
    let program = lowered(
        ShiftFixtureShape::Static(&[9, 7]),
        radix_mir::MirBuiltinEdgePolicy::Clamp,
        &[1, -1],
    );
    for (before, after) in [(0, 28), (4, 24)] {
        let mut stated = program.clone();
        let StageSpan::SplitLanes { reads, .. } = &mut stated.stages[0].span else {
            panic!()
        };
        reads[0].relative.as_mut().unwrap().before_bytes = Size::lit(before);
        reads[0].relative.as_mut().unwrap().after_bytes = Size::lit(after);
        let errors = radix_kir::validate(&stated, &Target::nvptx_sm80()).unwrap_err();
        assert!(
            errors.iter().any(|error| matches!(
                error,
                radix_kir::ValidationError::ReadWindowUnproven { .. }
            )),
            "before {before}, after {after}: {errors:?}"
        );
    }
}
