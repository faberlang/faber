//! Shift stencil spanning through the source-to-device pipeline.
mod common;

use common::shift_span::with_device_program;
use radix_kir::{Determinism, KernelTier, StageSpan, Target};
use radix_kir_lower::CollectionKernelPlan;
use radix_mir_lower::lower::LoweredMirUnit;

#[test]
fn whole_shift_stencil_pipeline_splits() {
    with_device_program(
        "behavior/tensor-shift/span-stencil/main.fab",
        |lowered, device, emissions| {
            for (unit, emission) in device.kernels.iter().zip(emissions) {
                let function = lowered
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| f.id == unit.function)
                    .unwrap();
                let name = function
                    .name
                    .map(|n| lowered.interner.resolve(n))
                    .unwrap_or("");
                if name != "whole" {
                    continue;
                }
                assert!(matches!(unit.plan, CollectionKernelPlan::Elementwise));
                let kernel = radix_kir_lower::lane::LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context: lowered.validated.validation(),
                    domain: Some(0),
                    rank: 0,
                    nested_workgroup: None,
                    functions: &lowered.validated.program().functions,
                    recoverable: &[],
                    checked_slots: &[],
                };
                let program = radix_kir_lower::lane::lower_spanned_tensor_kernel_with_provenance(
                    &kernel,
                    None,
                    &unit.plan,
                    &Target::nvptx_sm80(),
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .unwrap()
                .program;
                assert!(
                    matches!(program.stages[0].span, StageSpan::SplitLanes { .. }),
                    "{:?}",
                    program.stages[0].span
                );
                let input = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
                let reference = [3.0_f32, 5.0, 6.0, 6.0, 8.0, 9.0, 12.0, 14.0, 15.0];
                for part in 0..3_u32 {
                    let start = part as usize * 4;
                    let end = (start + 4).min(input.len());
                    let mut memory = radix_kir_oracle::Memory::new()
                        .with_buffer("b0", radix_kir_oracle::Buffer::from_f32(&input))
                        .with_buffer(
                            "b1",
                            radix_kir_oracle::Buffer::zeroed(
                                radix_kir::ScalarType::F32,
                                end - start,
                            ),
                        )
                        .with_range(radix_kir_lower::lane::LANE_WINDOW, part, part + 1)
                        .with_slab_origin("b1", start as u64, 0)
                        .with_extent("b0", 0, 3)
                        .with_extent("b0", 1, 3)
                        .with_extent("b1", 0, 3)
                        .with_extent("b1", 1, 3);
                    let run = radix_kir_oracle::run(&program, &mut memory).unwrap();
                    assert_eq!(run.fault, None);
                    assert_eq!(memory.buffer("b1").unwrap().f32s(), reference[start..end]);
                }
                return;
            }
            panic!("whole stencil was not emitted");
        },
    );
}

/// The four-neighbour `f64` stencil (`dst ⇇` over four clamped shift views,
/// the source itself and scalar constants) lowers to a lane split, and each of
/// eight partitions writes exactly its share of the reference.
#[test]
fn four_point_shift_stencil_pipeline_splits_eight_partitions() {
    with_device_program(
        "behavior/tensor-shift/span-stencil-four-point/main.fab",
        |lowered, device, emissions| {
            for (unit, emission) in device.kernels.iter().zip(emissions) {
                let function = lowered
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| f.id == unit.function)
                    .unwrap();
                let name = function
                    .name
                    .map(|n| lowered.interner.resolve(n))
                    .unwrap_or("");
                if name != "step_whole" {
                    continue;
                }
                assert!(matches!(unit.plan, CollectionKernelPlan::Elementwise));
                let kernel = radix_kir_lower::lane::LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context: lowered.validated.validation(),
                    domain: Some(0),
                    rank: 0,
                    nested_workgroup: None,
                    functions: &lowered.validated.program().functions,
                    recoverable: &[],
                    checked_slots: &[],
                };
                let program = radix_kir_lower::lane::lower_spanned_tensor_kernel_with_provenance(
                    &kernel,
                    None,
                    &unit.plan,
                    &Target::nvptx_sm80(),
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .unwrap()
                .program;
                assert!(
                    matches!(program.stages[0].span, StageSpan::SplitLanes { .. }),
                    "{:?}",
                    program.stages[0].span
                );
                let input: Vec<f64> = (1..=64).map(|v| f64::from(v)).collect();
                let reference = [
                    1.5625, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.4375, //
                    9.0625, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 15.9375, //
                    17.0625, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 23.9375, //
                    25.0625, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 31.9375, //
                    33.0625, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 39.9375, //
                    41.0625, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 47.9375, //
                    49.0625, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 55.9375, //
                    56.5625, 57.5, 58.5, 59.5, 60.5, 61.5, 62.5, 63.4375,
                ];
                for part in 0..8_u32 {
                    let start = part as usize * 8;
                    let end = (start + 8).min(input.len());
                    let mut memory = radix_kir_oracle::Memory::new()
                        .with_buffer(
                            "b0",
                            radix_kir_oracle::Buffer::from_bytes(
                                radix_kir::ScalarType::F64,
                                input.iter().flat_map(|v| v.to_le_bytes()).collect(),
                            ),
                        )
                        .with_buffer(
                            "b1",
                            radix_kir_oracle::Buffer::zeroed(
                                radix_kir::ScalarType::F64,
                                end - start,
                            ),
                        )
                        .with_range(radix_kir_lower::lane::LANE_WINDOW, part * 2, part * 2 + 2)
                        .with_slab_origin("b1", start as u64, 0)
                        .with_extent("b0", 0, 8)
                        .with_extent("b0", 1, 8)
                        .with_extent("b1", 0, 8)
                        .with_extent("b1", 1, 8);
                    let run = radix_kir_oracle::run(&program, &mut memory).unwrap();
                    assert_eq!(run.fault, None);
                    let written = memory.buffer("b1").unwrap();
                    let got: Vec<f64> = (0..end - start)
                        .map(|k| match written.read(k as i128).unwrap() {
                            radix_kir_oracle::Value::F64(v) => v,
                            other => panic!("partition {part}: {other:?}"),
                        })
                        .collect();
                    assert_eq!(got, reference[start..end], "partition {part}");
                }
                return;
            }
            panic!("step_whole was not emitted");
        },
    );
}

/// The four-neighbour `f64` stencil's split states a read window validation
/// proves for the source, so the span planner has a read set for it. The
/// kernel is generic in `R` and `C`: its clamped coordinates offset by `±C`
/// and `±1` cells of a runtime `C`, which has no literal halo, so the window
/// is the whole domain rather than a guessed one.
#[test]
fn four_point_shift_stencil_split_states_its_read_window() {
    with_device_program(
        "behavior/tensor-shift/span-stencil-four-point/main.fab",
        |lowered, device, emissions| {
            for (unit, emission) in device.kernels.iter().zip(emissions) {
                let function = lowered
                    .validated
                    .program()
                    .functions
                    .iter()
                    .find(|f| f.id == unit.function)
                    .unwrap();
                let name = function
                    .name
                    .map(|n| lowered.interner.resolve(n))
                    .unwrap_or("");
                if name != "step_whole" {
                    continue;
                }
                let kernel = radix_kir_lower::lane::LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context: lowered.validated.validation(),
                    domain: Some(0),
                    rank: 0,
                    nested_workgroup: None,
                    functions: &lowered.validated.program().functions,
                    recoverable: &[],
                    checked_slots: &[],
                };
                let program = radix_kir_lower::lane::lower_spanned_tensor_kernel_with_provenance(
                    &kernel,
                    None,
                    &unit.plan,
                    &Target::nvptx_sm80(),
                    KernelTier::Default,
                    Determinism::Bounded,
                )
                .unwrap()
                .program;
                let radix_kir::StageSpan::SplitLanes { reads, .. } = &program.stages[0].span else {
                    panic!("{:?}", program.stages[0].span)
                };
                let [window] = reads.as_slice() else {
                    panic!("{reads:?}")
                };
                assert_eq!(
                    window.target,
                    radix_kir::program::WriteTarget::Buffer("b0".to_owned())
                );
                assert_eq!(window.relative, None, "no literal halo for a runtime `C`");
                let (offset, length) = window.absolute.clone().expect("a whole-domain window");
                assert_eq!(offset.literal(), Ok(Some(0)));
                let length = length.literal().ok().flatten().expect("a literal length");
                assert!(radix_kir::validate(&program, &Target::nvptx_sm80()).is_ok());
                // Every cell a partition's clamped reads name lies in its window.
                for part in 0..8u32 {
                    let first = u64::from(part) * 2;
                    for cell in first * 4..(first + 2) * 4 {
                        let (row, col) = (cell / 8, cell % 8);
                        for (dy, dx) in [(0i64, 0i64), (-1, 0), (1, 0), (0, -1), (0, 1)] {
                            let read =
                                (row as i64 + dy).clamp(0, 7) * 8 + (col as i64 + dx).clamp(0, 7);
                            let read = u64::try_from(read).unwrap() * 8 + 8;
                            assert!(read <= length, "partition {part}: cell {cell} reads {read}");
                        }
                    }
                }
                return;
            }
            panic!("step_whole was not emitted");
        },
    );
}

const EIGHT: [f64; 64] = [
    1.5625, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.4375, //
    9.0625, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 15.9375, //
    17.0625, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 23.9375, //
    25.0625, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 31.9375, //
    33.0625, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 39.9375, //
    41.0625, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 47.9375, //
    49.0625, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 55.9375, //
    56.5625, 57.5, 58.5, 59.5, 60.5, 61.5, 62.5, 63.4375,
];

/// The cells of the `8 x 8` source a partition writing cells `[start, end)`
/// reads under one edge rule, enumerated independently of the lowering.
fn stencil_accesses(start: usize, end: usize, wrap: bool) -> Vec<usize> {
    let axis = |v: i64, n: i64| {
        if wrap {
            v.rem_euclid(n)
        } else {
            v.clamp(0, n - 1)
        }
    };
    (start..end)
        .flat_map(|cell| {
            let (row, col) = (cell / 8, cell % 8);
            [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
                .map(|(dy, dx)| (axis(row as i64 + dy, 8) * 8 + axis(col as i64 + dx, 8)) as usize)
        })
        .collect()
}

fn lower_lane_stencil(
    kernel: &str,
    lowered: &LoweredMirUnit<'_>,
    device: &radix_kir_lower::device_program::DeviceProgram,
    emissions: &[radix_kir_lower::KernelEmission],
) -> radix_kir::Program {
    for (unit, emission) in device.kernels.iter().zip(emissions) {
        let function = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|f| f.id == unit.function)
            .unwrap();
        let name = function
            .name
            .map(|n| lowered.interner.resolve(n))
            .unwrap_or("");
        if name != kernel {
            continue;
        }
        let radix_kir_lower::CollectionKernelPlan::LaneGrid {
            rank,
            nested_workgroup,
            ..
        } = &unit.plan
        else {
            panic!("{name}: {:?}", unit.plan)
        };
        let kernel = radix_kir_lower::lane::LaneKernel {
            name: &unit.entry,
            function: &emission.function,
            signature: &emission.signature,
            context: lowered.validated.validation(),
            domain: Some(0),
            rank: *rank,
            nested_workgroup: *nested_workgroup,
            functions: &lowered.validated.program().functions,
            recoverable: &[],
            checked_slots: &[],
        };
        return radix_kir_lower::lane::lower_spanned_lane_kernel_with_prelaunch_and_buffer_alignment(
            &kernel,
            None,
            &Target::nvptx_sm80(),
            KernelTier::Default,
            Determinism::Bounded,
            256,
        )
        .unwrap();
    }
    panic!("{kernel} was not emitted")
}

/// Runs one partition of an `8 x 8` `f64` lane split: the window `[8p, 8p + 8)`
/// over an output slab of eight cells at origin `8p`, and returns the slab.
fn run_partition(program: &radix_kir::Program, part: u32, input: &[f64]) -> Vec<f64> {
    let first = u64::from(part) * 8;
    let mut memory = radix_kir_oracle::Memory::new()
        .with_buffer(
            "b0",
            radix_kir_oracle::Buffer::from_bytes(
                radix_kir::ScalarType::F64,
                input.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        )
        .with_buffer(
            "b1",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::F64, 8),
        )
        .with_range(
            radix_kir_lower::lane::LANE_WINDOW,
            first as u32,
            first as u32 + 8,
        )
        .with_slab_origin("b1", first, 0)
        .with_extent("b0", 0, 8)
        .with_extent("b0", 1, 8)
        .with_extent("b1", 0, 8)
        .with_extent("b1", 1, 8);
    let run = radix_kir_oracle::run(program, &mut memory).unwrap();
    assert_eq!(run.fault, None, "partition {part}");
    (0..8)
        .map(
            |k| match memory.buffer("b1").unwrap().read(k as i128).unwrap() {
                radix_kir_oracle::Value::F64(v) => v,
                other => panic!("partition {part}: {other:?}"),
            },
        )
        .collect()
}

/// The source-level clamped four-neighbour lane stencil (`for from src at
/// [i, j] thread lane` reading `cur` and the shifted views through
/// `view[[i, j]]`, writing `dst[[i, j]]`) splits into eight lanes and states
/// a validated halo every one of its accesses lies in.
#[test]
fn clamped_lane_stencil_split_states_its_read_window() {
    with_device_program(
        "behavior/tensor-shift/span-stencil-lanes/main.fab",
        |lowered, device, emissions| {
            let program = lower_lane_stencil("clamp_lanes", lowered, device, emissions);
            let radix_kir::StageSpan::SplitLanes { reads, .. } = &program.stages[0].span else {
                panic!("{:?}", program.stages[0].span)
            };
            let [window] = reads.as_slice() else {
                panic!("{reads:?}")
            };
            assert_eq!(
                window.target,
                radix_kir::program::WriteTarget::Buffer("b0".to_owned())
            );
            assert_eq!(window.absolute, None);
            // One row above and below the lane's own cell: 8 cells of 8 bytes
            // at most on either side, less the lane's own cell.
            let relative = window.relative.clone().expect("a local halo");
            assert_eq!(relative.bytes_per_unit.literal(), Ok(Some(8)));
            assert_eq!(relative.before_bytes.literal(), Ok(Some(64)));
            assert_eq!(relative.after_bytes.literal(), Ok(Some(64)));
            assert!(radix_kir::validate(&program, &Target::nvptx_sm80()).is_ok());
            let input: Vec<f64> = (1..=64).map(f64::from).collect();
            for part in 0..8u32 {
                let (start, end) = (part as usize * 8, part as usize * 8 + 8);
                let low = start as i64 * 8 - 64;
                let high = end as i64 * 8 + 64;
                for cell in stencil_accesses(start, end, false) {
                    assert!(
                        (cell as i64 * 8..cell as i64 * 8 + 8)
                            .all(|byte| low <= byte && byte < high),
                        "partition {part}: cell {cell}"
                    );
                }
                assert_eq!(
                    run_partition(&program, part, &input),
                    EIGHT[start..end],
                    "partition {part}"
                );
            }
        },
    );
}

const WRAP_EIGHT: [f64; 64] = [
    5.5, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 11.5, //
    9.5, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 15.5, //
    17.5, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 23.5, //
    25.5, 26.0, 27.0, 28.0, 29.0, 30.0, 31.0, 31.5, //
    33.5, 34.0, 35.0, 36.0, 37.0, 38.0, 39.0, 39.5, //
    41.5, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0, 47.5, //
    49.5, 50.0, 51.0, 52.0, 53.0, 54.0, 55.0, 55.5, //
    53.5, 54.0, 55.0, 56.0, 57.0, 58.0, 59.0, 59.5,
];

/// The source-level wrapped four-neighbour lane stencil splits too. Its
/// wrapped rows reach every cell of the domain, and its wrapped columns and
/// its own cell stay inside it under the same guard, so the split states the
/// whole domain as its window: no halo, and no whole-buffer fallback.
#[test]
fn wrapped_lane_stencil_split_states_its_read_window() {
    with_device_program(
        "behavior/tensor-shift/span-stencil-lanes/main.fab",
        |lowered, device, emissions| {
            let program = lower_lane_stencil("wrap_lanes", lowered, device, emissions);
            let radix_kir::StageSpan::SplitLanes { reads, .. } = &program.stages[0].span else {
                panic!("{:?}", program.stages[0].span)
            };
            let [window] = reads.as_slice() else {
                panic!("{reads:?}")
            };
            assert_eq!(
                window.target,
                radix_kir::program::WriteTarget::Buffer("b0".to_owned())
            );
            assert_eq!(window.relative, None, "no halo around a wrapped row");
            let (offset, length) = window.absolute.clone().expect("the whole domain");
            assert_eq!(offset.literal(), Ok(Some(0)));
            assert_eq!(length.literal(), Ok(Some(64 * 8)));
            assert!(radix_kir::validate(&program, &Target::nvptx_sm80()).is_ok());
            let input: Vec<f64> = (1..=64).map(f64::from).collect();
            for part in 0..8u32 {
                let (start, end) = (part as usize * 8, part as usize * 8 + 8);
                for cell in stencil_accesses(start, end, true) {
                    assert!(cell * 8 + 8 <= 64 * 8, "partition {part}: cell {cell}");
                }
                assert_eq!(
                    run_partition(&program, part, &input),
                    WRAP_EIGHT[start..end],
                    "partition {part}"
                );
            }
        },
    );
}
