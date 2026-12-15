//! `corpus/device/c4-group-softmax` from its corpus source through the
//! product's own pipeline (parse, source checking, MIR lowering, the device
//! program plan). The row-softmax kernel is a strict-prefix `thread group`
//! over the row axis whose body runs a `thread lane` pass; the pass's own
//! element read is in range by construction (the group head's guard, the
//! pass's loop bound and the group's own source), so MIR lowers it as a
//! proven index: a GPU body states no bounds check for it, where a check
//! could fault a thread out of the workgroup-strided pass before its barrier.
use radix_kir::ScalarType;
use radix_kir::ir::StorePolicy;
use radix_kir_oracle::{Buffer, Memory, Value};
#[path = "common/group_softmax.rs"]
mod group_softmax;
use group_softmax::{CASE, with_softmax_kernel};

/// The index projections of the `softmax` kernel's reads of its source tensor
/// (the first parameter), in statement order.
fn softmax_source_reads() -> Vec<radix_mir::MirProjection> {
    with_softmax_kernel(CASE, |_, _, _, _, emissions, _| {
        let emission = &emissions[0];
        let source = emission.function.params[0].local;
        emission
            .function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                radix_mir::MirStatementKind::Assign {
                    value:
                        radix_mir::MirValue {
                            kind: radix_mir::MirValueKind::Operand(radix_mir::MirOperand::Place(place)),
                            ..
                        },
                    ..
                } if matches!(place.base, radix_mir::MirPlaceBase::Local(local) if local == source) => {
                    place.projections.first().cloned()
                }
                _ => None,
            })
            .collect::<Vec<_>>()
    })
}

#[test]
fn the_pass_reads_its_own_element_as_a_proven_index() {
    let projections = softmax_source_reads();
    assert_eq!(
        projections.len(),
        1,
        "the pass reads one element: {projections:?}"
    );
    assert!(
        matches!(
            projections.as_slice(),
            [radix_mir::MirProjection::ProvenIndex(_)]
        ),
        "the pass's element read of the group's source is proven, not checked: {projections:?}"
    );
}

/// `emit_document` for one GPU target: the kernel's classes lowered at the
/// default tier and encoded.
fn document(
    validated: &radix_mir::ValidatedMir<'_>,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    kernels: &[radix_kir_lower::KernelUnit],
    emissions: &[radix_kir_lower::KernelEmission],
    target: &radix_kir::Target,
) -> Result<String, radix_kir_lower::profile::DocumentRefusal> {
    radix_kir_lower::profile::emit_document(
        validated,
        metadata,
        kernels,
        emissions,
        target,
        radix_kir::Determinism::Bounded,
    )
}

#[test]
fn the_softmax_kernel_lowers_its_group_launch_strided_pass_and_barriers_on_metal_and_cuda() {
    use radix_kir::Target;
    for target in [Target::metal(), Target::nvptx_sm80()] {
        with_softmax_kernel(CASE, |validated, _, metadata, kernels, emissions, _| {
            // The kernel encodes at the default tier: no index of the pass is
            // checked, where a fault would take a thread out before its barrier.
            let document = document(validated, metadata, kernels, emissions, &target)
                .unwrap_or_else(|error| panic!("{}: {error:?}", target.id));
            assert!(
                document.contains(r#"("scope" (string "Workgroup"))"#),
                "{}: the folds are workgroup-scope: {document}",
                target.id
            );
            let classes = radix_kir_lower::profile::lower_kernel(
                validated,
                metadata,
                &kernels[0],
                &emissions[0],
                &target,
                radix_kir::Determinism::Bounded,
            )
            .expect("the kernel lowers at the default tier");
            assert_eq!(classes.len(), 1, "one launch class");
            radix_kir::validate(&classes[0], &target).expect("KIR validates");
        });
    }
}

/// The printed kernel folds at the width its launch states. The static
/// geometry and the call-site geometry (what the device launches) both give
/// the kernel workgroups of `GRID_REDUCE_WORKGROUP` threads, the call-site
/// geometry one workgroup per row, and the printed kernel sizes its fold
/// slots, bounds its thread group and strides its pass by that same width. A
/// width the two disagreed on would read unwritten threadgroup slots, or
/// write past them, on the device.
#[test]
fn the_group_kernel_prints_the_workgroup_width_its_launch_states() {
    use radix_kir::Target;
    let width = radix_kir_lower::kernel_plan::GRID_REDUCE_WORKGROUP;
    let shapes = [vec![2, 4], vec![2, 4], vec![2], vec![2]];
    for target in [Target::metal(), Target::nvptx_sm80()] {
        with_softmax_kernel(CASE, |validated, _, metadata, kernels, emissions, _| {
            let launch = &kernels[0].launch;
            assert_eq!(
                (launch.workgroup.x, launch.workgroup.y, launch.workgroup.z),
                (width, 1, 1),
                "{}: the static launch width",
                target.id
            );
            let call = radix_kir_lower::device_program::launch_geometry::geometry_for_call(
                &kernels[0],
                &shapes,
            )
            .unwrap_or_else(|error| panic!("{}: the call-site geometry: {error:?}", target.id));
            assert_eq!(
                (call.grid, call.block),
                ([2, 1, 1], [width, 1, 1]),
                "{}: the launched grid and block",
                target.id
            );
            let classes = radix_kir_lower::profile::lower_kernel(
                validated,
                metadata,
                &kernels[0],
                &emissions[0],
                &target,
                radix_kir::Determinism::Bounded,
            )
            .expect("the kernel lowers at the default tier");
            assert_eq!(classes.len(), 1, "one launch class");
            radix_kir::validate(&classes[0], &target).expect("KIR validates");
        });
    }
}

/// Every statement of `block`, depth first: the blocks of its `If` and loop
/// statements included.
fn statements<'s>(block: &'s radix_kir::ir::Block, out: &mut Vec<&'s radix_kir::ir::Stmt>) {
    use radix_kir::ir::Stmt;
    for stmt in block {
        out.push(stmt);
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                statements(then_block, out);
                statements(else_block, out);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => statements(body, out),
            _ => {}
        }
    }
}

/// Every `Barrier` of `block` and of the blocks its `If` and loop statements
/// nest is the statement after the strided pass, never inside that pass.
/// Any other placement returns a description of the breach; `passes` counts
/// the strided passes met.
fn barriers_follow_the_pass(
    block: &radix_kir::ir::Block,
    passes: &mut usize,
) -> Result<(), String> {
    use radix_kir::ir::Stmt;
    let mut after_pass = false;
    for (at, stmt) in block.iter().enumerate() {
        if after_pass {
            after_pass = false;
            continue;
        }
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                barriers_follow_the_pass(then_block, passes)?;
                barriers_follow_the_pass(else_block, passes)?;
            }
            Stmt::For { body, .. } => {
                *passes += 1;
                let mut nested: Vec<&Stmt> = Vec::new();
                statements(body, &mut nested);
                if let Some(inner) = nested.iter().find(|stmt| matches!(stmt, Stmt::Barrier)) {
                    return Err(format!("a barrier sits inside the strided pass: {inner:?}"));
                }
                match block.get(at + 1) {
                    Some(Stmt::Barrier) => after_pass = true,
                    next => {
                        return Err(format!(
                            "the strided pass is not followed by a barrier: {next:?}"
                        ));
                    }
                }
            }
            Stmt::Loop { body, .. } => barriers_follow_the_pass(body, passes)?,
            Stmt::Barrier => {
                return Err("a barrier that does not follow the strided pass".to_owned());
            }
            _ => {}
        }
    }
    Ok(())
}

/// On both GPU targets every thread of the workgroup reaches the kernel's
/// barrier, and reaches it once: the `Barrier` is the statement after the
/// strided pass, in its block, never inside the pass. A row is usually
/// narrower than the workgroup, so the threads past its width run zero
/// iterations and would never reach a barrier inside the loop, which both
/// devices leave undefined.
#[test]
fn the_pass_barrier_follows_the_strided_loop_on_metal_and_cuda() {
    use radix_kir::Target;
    with_softmax_kernel(CASE, |validated, _, metadata, kernels, emissions, _| {
        for target in [Target::metal(), Target::nvptx_sm80()] {
            let classes = radix_kir_lower::profile::lower_kernel(
                validated,
                metadata,
                &kernels[0],
                &emissions[0],
                &target,
                radix_kir::Determinism::Bounded,
            )
            .unwrap_or_else(|error| panic!("{}: the kernel lowers: {error:?}", target.id));
            let program = &classes[0];
            let kernels: Vec<_> = program
                .stages
                .iter()
                .filter_map(|stage| stage.kernel())
                .collect();
            assert_eq!(kernels.len(), 1, "{}: one kernel stage", target.id);
            let mut passes = 0;
            barriers_follow_the_pass(&kernels[0].body, &mut passes)
                .unwrap_or_else(|breach| panic!("{}: {breach}", target.id));
            assert_eq!(passes, 1, "{}: the one strided pass", target.id);
        }
    });
}

/// The same kernel on Cranelift, which has no barrier: the group head's
/// guard and its two folds, then the pass as the kernel's one counted loop,
/// from 0 to the row width in steps of one, and no `Barrier` anywhere. Each
/// GPU target states that pass from its own thread and in steps of the
/// workgroup width, and ends it at a `Barrier` the serial pass has no use
/// for.
#[test]
fn the_group_kernel_lowers_on_cranelift_as_a_serial_pass_without_a_barrier() {
    use radix_kir::ir::Stmt;
    use radix_kir::{Size, Target};
    let width = radix_kir_lower::kernel_plan::GRID_REDUCE_WORKGROUP;
    with_softmax_kernel(CASE, |validated, _, metadata, kernels, emissions, _| {
        for (target, serial) in [
            (Target::cranelift(), true),
            (Target::metal(), false),
            (Target::nvptx_sm80(), false),
        ] {
            let classes = radix_kir_lower::profile::lower_kernel(
                validated,
                metadata,
                &kernels[0],
                &emissions[0],
                &target,
                radix_kir::Determinism::Bounded,
            )
            .unwrap_or_else(|error| panic!("{}: the kernel lowers: {error:?}", target.id));
            assert_eq!(classes.len(), 1, "{}: one launch class", target.id);
            let program = &classes[0];
            let mut all: Vec<&Stmt> = Vec::new();
            for stage in &program.stages {
                if let Some(kernel) = stage.kernel() {
                    statements(&kernel.body, &mut all);
                }
            }
            assert!(!all.is_empty(), "{}: the kernel has a body", target.id);
            let barriers = all
                .iter()
                .filter(|stmt| matches!(stmt, Stmt::Barrier))
                .count();
            assert_eq!(
                barriers,
                usize::from(!serial),
                "{}: the barriers the pass ends at",
                target.id
            );
            let passes = all
                .iter()
                .filter(|stmt| matches!(stmt, Stmt::For { .. }))
                .collect::<Vec<_>>();
            assert_eq!(passes.len(), 1, "{}: the pass", target.id);
            let Stmt::For {
                from,
                to,
                step,
                body,
                ..
            } = passes[0]
            else {
                unreachable!("a counted loop");
            };
            if serial {
                assert!(
                    matches!(
                        from,
                        radix_kir::ir::Expr::Const(radix_kir::ir::Constant::Int { value: 0, .. })
                    ),
                    "{}: the serial pass starts at 0: {from:?}",
                    target.id
                );
            } else {
                assert!(
                    !matches!(
                        from,
                        radix_kir::ir::Expr::Const(radix_kir::ir::Constant::Int { value: 0, .. })
                    ),
                    "{}: the GPU pass starts at the thread id: {from:?}",
                    target.id
                );
            }
            assert!(
                matches!(
                    to,
                    radix_kir::ir::Expr::Const(radix_kir::ir::Constant::Int { value: 4, .. })
                ),
                "{}: the pass ends at the row width: {to:?}",
                target.id
            );
            assert_eq!(
                *step,
                if serial {
                    Size::lit(1)
                } else {
                    Size::lit(width.into())
                },
                "{}: the pass's step",
                target.id
            );
            assert!(
                body.iter().all(|stmt| !matches!(stmt, Stmt::For { .. })),
                "{}: the pass is the innermost loop",
                target.id
            );
        }
    });
}

/// An `f32` buffer holding `values`, one cell each.
fn f32_buffer(values: &[f32]) -> Buffer {
    let mut buffer = Buffer::zeroed(ScalarType::F32, values.len());
    for (index, value) in values.iter().enumerate() {
        buffer
            .write(index as i128, &Value::F32(*value), StorePolicy::Trapping)
            .expect("a cell of the fixture");
    }
    buffer
}

/// The first `cells` values of the buffer `name`, each an `f32` cell.
fn read_f32s(memory: &Memory, name: &str, cells: usize) -> Vec<f32> {
    (0..cells)
        .map(
            |index| match memory.buffer(name).unwrap().read(index as i128).unwrap() {
                Value::F32(value) => value,
                other => panic!("{name}[{index}] is not an f32 cell: {other:?}"),
            },
        )
        .collect()
}

/// A device memory holding the kernel's four tensors over `rows`: the source
/// `b0` with the rows, and the zeroed normalized cells `b1`, the maxima `b2`
/// and the totals `b3`.
fn softmax_memory(rows: &[Vec<f32>]) -> Memory {
    let count = rows.len();
    let columns = rows[0].len();
    let mut memory = Memory::new()
        .with_buffer("b0", f32_buffer(&rows.concat()))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, count * columns))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, count))
        .with_buffer("b3", Buffer::zeroed(ScalarType::F32, count));
    for buffer in ["b0", "b1"] {
        for (axis, extent) in [count as u64, columns as u64].into_iter().enumerate() {
            memory = memory.with_extent(buffer, axis as u8, extent);
        }
    }
    for buffer in ["b2", "b3"] {
        memory = memory.with_extent(buffer, 0, count as u64);
    }
    memory
}

/// The `softmax` kernel of `case`, run in the KIR oracle as `target` launches
/// it (one workgroup of `GRID_REDUCE_WORKGROUP` threads per row) over `rows`
/// held in its source tensor: the maxima, the totals and the normalized cells
/// it wrote. Another launch shape, or a fault, panics.
fn softmax_writes(
    case: &str,
    target: &radix_kir::Target,
    rows: &[Vec<f32>],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let width = radix_kir_lower::kernel_plan::GRID_REDUCE_WORKGROUP;
    with_softmax_kernel(case, |validated, _, metadata, kernels, emissions, _| {
        let count = rows.len();
        let columns = rows[0].len();
        let matrix = vec![count as u64, columns as u64];
        let geometry = radix_kir_lower::device_program::launch_geometry::geometry_for_call(
            &kernels[0],
            &[
                matrix.clone(),
                matrix,
                vec![count as u64],
                vec![count as u64],
            ],
        )
        .unwrap_or_else(|error| panic!("{}: the call-site geometry: {error:?}", target.id));
        assert_eq!(
            (geometry.grid, geometry.block),
            ([count as u32, 1, 1], [width, 1, 1]),
            "{}: the launched grid and block",
            target.id
        );
        let programs = radix_kir_lower::profile::lower_kernel(
            validated,
            metadata,
            &kernels[0],
            &emissions[0],
            target,
            radix_kir::Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("{}: the kernel lowers: {error:?}", target.id));
        assert_eq!(programs.len(), 1, "{}: one launch class", target.id);
        let mut memory = softmax_memory(rows);
        let run = radix_kir_oracle::run_legalized(&programs[0], target, &mut memory)
            .unwrap_or_else(|error| panic!("{}: the oracle runs the kernel: {error}", target.id));
        assert_eq!(run.fault, None, "{}: the kernel does not fault", target.id);
        (
            read_f32s(&memory, "b2", count),
            read_f32s(&memory, "b3", count),
            read_f32s(&memory, "b1", count * columns),
        )
    })
}

/// The case's `+++ text stdout` oracle, one `f32` per line: each row's
/// maximum, then its total, then the normalized cells row by row.
fn stdout_oracle() -> Vec<f32> {
    CASE.split_once("\n+++ text stdout\n")
        .unwrap()
        .1
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            line.trim()
                .parse::<f32>()
                .expect("an f32 line of the oracle")
        })
        .collect()
}

/// The case's source tensor, the `[[...], [...]]` literal `main` binds to
/// `src`: one `f32` vector per row. The kernel's signature states the same
/// `[rows, columns]` shape.
fn source_rows(case: &str) -> Vec<Vec<f32>> {
    let declaration = case
        .lines()
        .find(|line| line.contains(" src ← [["))
        .expect("the case binds `src` to a literal");
    let literal = declaration
        .split_once(" src ← ")
        .unwrap()
        .1
        .split_once(" ↦ ")
        .unwrap()
        .0;
    let rows = literal
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split("], [")
        .map(|row| {
            row.trim()
                .trim_start_matches('[')
                .trim_end_matches(']')
                .split(", ")
                .map(|cell| cell.parse::<f32>().expect("an f32 cell of `src`"))
                .collect::<Vec<f32>>()
        })
        .collect::<Vec<Vec<f32>>>();
    assert!(
        case.contains(&format!("tensor<f32, [{}, {}]>", rows.len(), rows[0].len())),
        "the kernel takes `src` at the shape of its literal"
    );
    rows
}

/// The GPU-shaped kernel, run as each target launches it (one workgroup of
/// `GRID_REDUCE_WORKGROUP` threads per row: two workgroup-scope folds, then
/// the strided pass and its barriers) over the case's own source tensor,
/// produces the CPU oracle, the case's `+++ text stdout`: each row's maximum,
/// its total, then its normalized cells. The data are small whole numbers and
/// dyadic quotients, so the values are exact. The KIR oracle is the in-lane
/// stand-in for the device; the device runs stay with the hardware tests.
#[test]
fn the_softmax_kernel_produces_the_cpu_oracle_on_the_gpu_shaped_kir_of_metal_and_cuda() {
    use radix_kir::Target;

    let rows = source_rows(CASE);
    let count = rows.len();
    let columns = rows[0].len();
    let oracle = stdout_oracle();
    assert_eq!(
        oracle.len(),
        2 * count + count * columns,
        "the oracle: each row's maximum, its total, then its normalized cells"
    );
    let (maxima, rest) = oracle.split_at(count);
    let (totals, cells) = rest.split_at(count);
    for target in [Target::metal(), Target::nvptx_sm80()] {
        let (written_maxima, written_totals, written_cells) = softmax_writes(CASE, &target, &rows);
        assert_eq!(written_maxima, maxima, "{}: the maxima", target.id);
        assert_eq!(written_totals, totals, "{}: the totals", target.id);
        assert_eq!(written_cells, cells, "{}: the normalized cells", target.id);
    }
}

/// The corpus case with its `[2, 4]` tensors widened to `[2, columns]`, each
/// row's cell given by `cell`.
fn widened_case(columns: usize, cell: impl Fn(usize, usize) -> f32) -> String {
    let rows = (0..2)
        .map(|row| {
            format!(
                "[{}]",
                (0..columns)
                    .map(|column| format!("{:.1}", cell(row, column)))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    CASE.replace("[2, 4]", &format!("[2, {columns}]")).replace(
        "[[1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 5.0, 7.0]]",
        &format!("[{rows}]"),
    )
}

/// Rows wider than the workgroup give the chunk loop and the strided pass
/// more than one round: 264 columns (the workgroup and 8 more) take a second
/// chunk of 8 lanes, 512 exactly two full chunks, and 600 a third chunk of
/// 88 lanes, and the pass hands lanes 0..8, every lane and lanes 0..88 a
/// second element. The cells are small whole numbers, so every partial sum is
/// exact in whatever order the folds add them, and each normalized cell is
/// the correctly rounded `f32` quotient.
#[test]
fn the_group_softmax_kernel_normalizes_rows_wider_than_its_workgroup_on_metal_and_cuda() {
    use radix_kir::Target;

    let width = radix_kir_lower::kernel_plan::GRID_REDUCE_WORKGROUP as usize;
    let cell = |row: usize, column: usize| (1 + column % [7, 5][row]) as f32;
    for columns in [width + 8, 2 * width, 2 * width + 88] {
        let rows: Vec<Vec<f32>> = (0..2)
            .map(|row| (0..columns).map(|column| cell(row, column)).collect())
            .collect();
        let case = widened_case(columns, cell);
        let totals: Vec<f32> = rows.iter().map(|row| row.iter().sum()).collect();
        let cells: Vec<f32> = rows
            .iter()
            .zip(&totals)
            .flat_map(|(row, total)| row.iter().map(|value| value / *total))
            .collect();
        for target in [Target::metal(), Target::nvptx_sm80()] {
            let (written_maxima, written_totals, written_cells) =
                softmax_writes(&case, &target, &rows);
            assert_eq!(
                written_maxima,
                [7.0f32, 5.0],
                "{}: {columns} columns: the maxima",
                target.id
            );
            assert_eq!(
                written_totals, totals,
                "{}: {columns} columns: the totals",
                target.id
            );
            assert_eq!(
                written_cells, cells,
                "{}: {columns} columns: the normalized cells",
                target.id
            );
        }
    }
}

#[test]
fn suffix_continue_keeps_later_strided_cells_and_pass_barrier() {
    use radix_kir::Target;

    let width = radix_kir_lower::kernel_plan::GRID_REDUCE_WORKGROUP as usize;
    let columns = 2 * width + 8;
    let cell = |_: usize, _: usize| 1.0;
    let rows = vec![vec![1.0; columns]; 2];
    // Continue once on the first round and once on a later round. In either
    // case, the same thread must still process its next strided cell.
    for skipped in [0, width] {
        let case = widened_case(columns, cell).replace(
            "for from src at [j] thread lane let v { dst[[i, j]] ← v / t }",
            &format!("for from src at [j] thread lane let v {{ if j ≡ {skipped} {{ continue }} dst[[i, j]] ← v / t }}"),
        );
        assert!(case.contains("{ continue }"));
        let mut expected = vec![1.0 / columns as f32; columns * 2];
        expected[skipped] = 0.0;
        expected[columns + skipped] = 0.0;
        for target in [Target::metal(), Target::nvptx_sm80()] {
            let (_, _, cells) = softmax_writes(&case, &target, &rows);
            assert_eq!(
                cells, expected,
                "{}: later cells survive continue at {skipped}",
                target.id
            );
        }
        with_softmax_kernel(&case, |validated, _, metadata, kernels, emissions, _| {
            for target in [Target::metal(), Target::nvptx_sm80()] {
                let programs = radix_kir_lower::profile::lower_kernel(
                    validated,
                    metadata,
                    &kernels[0],
                    &emissions[0],
                    &target,
                    radix_kir::Determinism::Bounded,
                )
                .expect("lower kernel");
                let kernel = programs[0]
                    .stages
                    .iter()
                    .find_map(|stage| stage.kernel())
                    .unwrap();
                let mut passes = 0;
                barriers_follow_the_pass(&kernel.body, &mut passes).expect("pass barrier");
                assert_eq!(passes, 1);
            }
        });
    }
}

#[test]
fn group_write_scopes_follow_the_softmax_body() {
    with_softmax_kernel(CASE, |_, _, _, _, emissions, _| {
        let emission = &emissions[0];
        let writes = radix_kir_lower::group_write_scope::full_domain_writes(
            &emission.function,
            &emission.signature,
        );
        assert_eq!(writes, [1].into_iter().collect());
    });
}

#[test]
fn behavior_softmax_locales_plan_one_dispatch_for_two_rows() {
    use radix_kir_lower::device_program::launch_geometry::{LaunchStages, launch_stages_for_call};
    let shapes = [vec![2, 4], vec![2, 4], vec![2], vec![2]];
    for case in [
        include_str!("../../../corpus/behavior/filum-group/en-group-softmax/main.fab"),
        include_str!("../../../corpus/behavior/filum-group/la-group-softmax/main.fab"),
    ] {
        with_softmax_kernel(case, |_, _, _, kernels, emissions, _| {
            let inner_launches = emissions
                .iter()
                .flat_map(|emission| &emission.function.blocks)
                .flat_map(|block| &block.statements)
                .filter(|statement| {
                    matches!(&statement.kind,
                    radix_mir::MirStatementKind::RuntimeCall { call, .. }
                        if matches!(call.intrinsic, radix_mir::MirIntrinsic::HostLaneLaunch(_)))
                })
                .count();
            assert_eq!(inner_launches, 0, "no host lane launches inside the kernel");
            let stages = launch_stages_for_call(&kernels[0], &shapes).expect("launch geometry");
            let LaunchStages::Single(geometry) = stages else {
                panic!("expected one launch: {stages:?}")
            };
            assert_eq!(geometry.grid, [2, 1, 1]);
        });
    }
}
