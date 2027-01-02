//! Focused unit tests for `space_opt_prep` (`#3100`). Zero embedded Faber source.

use crate::space_opt_prep::{
    SpaceOptPrepConfig, SpaceOptPrepError, SpaceOptPrepSource, SpaceOptRowAtom,
    SpaceOptRowConstAtom, SpaceOptRowResidual, SpaceOptRowWeight, build_factor_prep_program,
    build_factor_prep_stage,
};
use radix_kir::build::expr::{
    add, convert, group_size_x, group_x, lit_u64, lt, mul, scratch_at, thread_x,
};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::{
    Access, Launch, Program, ScalarType, Size, SpanReason, Stage, StageSpan, StageWork, Target,
};
use radix_kir_clif::abi::{self, PackedArgRepr};
use radix_kir_clif::kir::compile_lane_stage;
use radix_kir_oracle::{Buffer, Memory, run as run_oracle};
use radix_mir::{
    MirDeviceAxisDomain, MirDeviceConstantFactor, MirDeviceFactorCapture,
    MirDeviceFactorCaptureKind, MirDeviceFactorSlice, MirDeviceFactorTerm, MirDeviceIntRange,
    MirDeviceIntWidth, MirDeviceMembership, MirDeviceOutputBinding, MirDevicePairFactor,
    MirDeviceRowAxisIndexMode, MirDeviceScratchLimits, MirDeviceSpaceExtremumOp,
    MirDeviceSpaceFactorPlan, MirDeviceTieBreak, MirDeviceUnaryFactor, MirFactorCaptureId,
    MirLocalId,
};
use std::collections::BTreeMap;

fn slice(offset_cells: u64, len_cells: u64, cell_bytes: u64) -> MirDeviceFactorSlice {
    MirDeviceFactorSlice {
        offset_cells,
        len_cells,
        offset_bytes: offset_cells * cell_bytes,
        len_bytes: len_cells * cell_bytes,
    }
}

/// Dials `[3, 3, 2]` plan from `#3068`/`#3099`:
/// `(a + b + c - 4)^2 + (2*a - b + 2*c - 1)^2`
/// with `a in [0, 2, 1]`, `b in [0, 1, 3]`, `c in [0, 2]`.
/// Constant: `17`; unary: `5a^2 - 12a`, `2b^2 - 6b`, `5c^2 - 12c`;
/// pairs: `-2ab`, `10ac`, `-2bc`. Total: 30 cells.
fn dials_scalar_plan(cell_width: MirDeviceIntWidth) -> MirDeviceSpaceFactorPlan {
    let cb = cell_width.bytes();
    MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::Min,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ScalarScore {
            output_width: cell_width,
            has_fallback: false,
        },
        ordered_extents: vec![3, 3, 2],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1), MirLocalId(2)],
        term_binder: MirLocalId(3),
        axis_domains: vec![
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2, 1]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1, 3]),
            MirDeviceAxisDomain::ExplicitValues(vec![0, 2]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: Vec::new(),
        table_cell_width: cell_width,
        accumulator_width: cell_width,
        device_max_bits: 64,
        proven_score_range: MirDeviceIntRange { lo: -73, hi: 200 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -100, hi: 300 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, cb),
            terms: vec![MirDeviceFactorTerm::Constant { value: 17 }],
            proven_range: MirDeviceIntRange { lo: 17, hi: 17 },
        },
        unary: vec![
            MirDeviceUnaryFactor {
                axis: 0,
                extent: 3,
                slice: slice(1, 3, cb),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 0,
                        coeff: -12,
                    },
                ],
                proven_range: MirDeviceIntRange { lo: -24, hi: 20 },
            },
            MirDeviceUnaryFactor {
                axis: 1,
                extent: 3,
                slice: slice(4, 3, cb),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 1, coeff: 2 },
                    MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: -6 },
                ],
                proven_range: MirDeviceIntRange { lo: -18, hi: 18 },
            },
            MirDeviceUnaryFactor {
                axis: 2,
                extent: 2,
                slice: slice(7, 2, cb),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 2, coeff: 5 },
                    MirDeviceFactorTerm::AxisLinear {
                        axis: 2,
                        coeff: -12,
                    },
                ],
                proven_range: MirDeviceIntRange { lo: -24, hi: 20 },
            },
        ],
        pairs: vec![
            MirDevicePairFactor {
                left_axis: 0,
                right_axis: 1,
                left_extent: 3,
                right_extent: 3,
                slice: slice(9, 9, cb),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 0,
                    right_axis: 1,
                    coeff: -2,
                }],
                proven_range: MirDeviceIntRange { lo: -12, hi: 6 },
            },
            MirDevicePairFactor {
                left_axis: 0,
                right_axis: 2,
                left_extent: 3,
                right_extent: 2,
                slice: slice(18, 6, cb),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 0,
                    right_axis: 2,
                    coeff: 10,
                }],
                proven_range: MirDeviceIntRange { lo: 0, hi: 40 },
            },
            MirDevicePairFactor {
                left_axis: 1,
                right_axis: 2,
                left_extent: 3,
                right_extent: 2,
                slice: slice(24, 6, cb),
                terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                    left_axis: 1,
                    right_axis: 2,
                    coeff: -2,
                }],
                proven_range: MirDeviceIntRange { lo: -12, hi: 6 },
            },
        ],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: cb,
            alignment_bytes: cb,
            max_scratch_bytes: 1_048_576,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 30,
            padded_total_bytes: 30 * cb,
        },
    }
}

fn dials_expected_cells_reference() -> [i64; 30] {
    let a_vals = [0i64, 2, 1];
    let b_vals = [0i64, 1, 3];
    let c_vals = [0i64, 2];
    let mut out = [0i64; 30];
    out[0] = 17;
    for (i, &a) in a_vals.iter().enumerate() {
        out[1 + i] = 5 * a * a - 12 * a;
    }
    for (i, &b) in b_vals.iter().enumerate() {
        out[4 + i] = 2 * b * b - 6 * b;
    }
    for (i, &c) in c_vals.iter().enumerate() {
        out[7 + i] = 5 * c * c - 12 * c;
    }
    for (i, &a) in a_vals.iter().enumerate() {
        for (j, &b) in b_vals.iter().enumerate() {
            out[9 + i * 3 + j] = -2 * a * b;
        }
    }
    for (i, &a) in a_vals.iter().enumerate() {
        for (k, &c) in c_vals.iter().enumerate() {
            out[18 + i * 2 + k] = 10 * a * c;
        }
    }
    for (j, &b) in b_vals.iter().enumerate() {
        for (k, &c) in c_vals.iter().enumerate() {
            out[24 + j * 2 + k] = -2 * b * c;
        }
    }
    out
}

fn reconstruct_dials_score(cells: &[i64], ia: usize, ib: usize, ic: usize) -> i64 {
    cells[0]
        + cells[1 + ia]
        + cells[4 + ib]
        + cells[7 + ic]
        + cells[9 + ia * 3 + ib]
        + cells[18 + ia * 2 + ic]
        + cells[24 + ib * 2 + ic]
}

fn run_oracle_with_readback(
    source: &SpaceOptPrepSource,
    config: &SpaceOptPrepConfig,
    target: &Target,
    memory: &Memory,
) -> Vec<i64> {
    let (scratch, stage, layout) =
        build_factor_prep_stage(source, config, target).expect("prep stage should build");
    let count = layout.logical_cell_count;
    let mut copy_k = KernelBuilder::new("test_readback");
    copy_k.lane_domain();
    let out = copy_k.buffer("out", layout.cell_scalar, Access::Write);
    let gid = copy_k.bind(add(
        mul(
            convert(group_x(), ScalarType::U64),
            convert(group_size_x(), ScalarType::U64),
        ),
        convert(thread_x(), ScalarType::U64),
    ));
    copy_k.if_then(lt(gid.clone(), lit_u64(count)), |k| {
        k.store(
            out.at(gid.clone()),
            radix_kir::build::expr::load(scratch_at(&layout.scratch_name, gid)),
        );
    });
    let wg_x = u64::from(layout.workgroup_x);
    let copy_stage = Stage {
        work: StageWork::Kernel(copy_k.finish()),
        launch: Launch::linear(Size::lit(wg_x), Size::lit(count.div_ceil(wg_x))),
        span: StageSpan::First {
            reason: SpanReason::Staged,
        },
        wide_buffers: Vec::new(),
    };

    let mut pb = ProgramBuilder::new(&config.program_name, target, config.tier);
    pb.determinism(config.determinism);
    pb.scratch(&scratch.name, scratch.elem, scratch.len, scratch.init);
    let mut program: Program = pb.build();
    program.stages.push(stage);
    program.stages.push(copy_stage);
    radix_kir::validate(&program, target).expect("composed oracle readback program must validate");

    let mut mem = memory.clone();
    mem.buffers.insert(
        "out".to_owned(),
        Buffer::zeroed(layout.cell_scalar, count as usize),
    );
    let exec = run_oracle(&program, &mut mem).expect("oracle execution must succeed");
    assert_eq!(exec.fault, None, "oracle execution must not fault");
    let out_buf = &mem.buffers["out"];
    match layout.cell_scalar {
        ScalarType::I32 => out_buf
            .bytes()
            .chunks_exact(4)
            .map(|chunk| i64::from(i32::from_le_bytes(chunk.try_into().expect("4 bytes"))))
            .collect(),
        ScalarType::I64 => out_buf
            .bytes()
            .chunks_exact(8)
            .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("8 bytes")))
            .collect(),
        other => panic!("unexpected cell scalar {other:?}"),
    }
}

fn run_clif_prep(
    stage: &radix_kir_clif::kir::KirLaneStage,
    buffers: &mut [(&str, Vec<u8>, bool)],
    scratch_bytes: &mut [u8],
    lane_end: u64,
) {
    run_clif_prep_with_scalars(stage, buffers, &[], scratch_bytes, lane_end);
}

fn run_clif_prep_with_scalars(
    stage: &radix_kir_clif::kir::KirLaneStage,
    buffers: &mut [(&str, Vec<u8>, bool)],
    scalars: &[(&str, Vec<u8>)],
    scratch_bytes: &mut [u8],
    lane_end: u64,
) {
    let mut constants_storage: Vec<Vec<u8>> = Vec::new();
    let mut rows = Vec::with_capacity(stage.stage.bindings.len());
    enum RowKind {
        Buffer(usize),
        Scratch,
        Constants(usize),
    }
    let mut kinds = Vec::with_capacity(stage.stage.bindings.len());
    for binding in &stage.stage.bindings {
        match &binding.source {
            radix_kir::printer::BindingSource::Param(radix_kir::param::BoundParam::Buffer {
                name,
                ..
            }) => {
                let idx = buffers
                    .iter()
                    .position(|(bname, _, _)| bname == name)
                    .expect("bound buffer must exist");
                kinds.push(RowKind::Buffer(idx));
            }
            radix_kir::printer::BindingSource::Scratch(_) => {
                kinds.push(RowKind::Scratch);
            }
            radix_kir::printer::BindingSource::Constants(block) => {
                let mut bytes = vec![0u8; block.size as usize];
                for entry in &block.entries {
                    let radix_kir::ConstantValue::Scalar { name, .. } = &entry.value else {
                        panic!("unexpected constant entry in prep test: {:?}", entry.value);
                    };
                    let (_, val_bytes) = scalars
                        .iter()
                        .find(|(sname, _)| sname == name)
                        .expect("bound scalar must exist");
                    let start = entry.offset as usize;
                    bytes[start..start + val_bytes.len()].copy_from_slice(val_bytes);
                }
                let idx = constants_storage.len();
                constants_storage.push(bytes);
                kinds.push(RowKind::Constants(idx));
            }
            other => panic!("unexpected binding source in prep test: {other:?}"),
        }
    }
    for kind in kinds {
        match kind {
            RowKind::Buffer(idx) => {
                let (_, bytes, _) = &buffers[idx];
                rows.push(PackedArgRepr {
                    read: bytes.as_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 0,
                });
            }
            RowKind::Scratch => {
                rows.push(PackedArgRepr {
                    read: scratch_bytes.as_ptr(),
                    scratch: scratch_bytes.as_mut_ptr(),
                    len: scratch_bytes.len(),
                    element: 1,
                });
            }
            RowKind::Constants(idx) => {
                let bytes = &constants_storage[idx];
                rows.push(PackedArgRepr {
                    read: bytes.as_ptr(),
                    scratch: std::ptr::null_mut(),
                    len: bytes.len(),
                    element: 0,
                });
            }
        }
    }
    let mut status = [u32::MAX; 4];
    unsafe {
        (stage.entry())(0, lane_end, rows.as_ptr(), rows.len(), status.as_mut_ptr());
    }
    assert_eq!(
        status[abi::STATUS_KIND],
        abi::STATUS_OK,
        "clif prep kernel faulted: {status:?}"
    );
}

#[test]
fn space_opt_6_2_dials_30_cells_cpu_kir_matches_phase2_oracle() {
    let plan = dials_scalar_plan(MirDeviceIntWidth::I64);
    let source = SpaceOptPrepSource::FromMirPlan {
        plan,
        capture_names: Vec::new(),
    };
    let config = SpaceOptPrepConfig::new("dials_prep", 4096);

    // Validate for both Target::cranelift() and Target::metal().
    let clif_target = Target::cranelift();
    let metal_target = Target::metal();
    let (clif_prog, clif_layout) =
        build_factor_prep_program(&source, &config, &clif_target).expect("cranelift program");
    let (_, metal_layout) =
        build_factor_prep_program(&source, &config, &metal_target).expect("metal program");
    assert_eq!(clif_layout.logical_cell_count, 30);
    assert_eq!(metal_layout.logical_cell_count, 30);

    // Execute standalone prep program directly in oracle (verifies zero faults & exact lanes).
    let mut empty_mem = Memory::new();
    let exec = run_oracle(&clif_prog, &mut empty_mem).expect("standalone oracle run");
    assert_eq!(exec.fault, None);

    // Execute composed oracle readback on both Cranelift and Metal targets.
    let oracle_cells_clif =
        run_oracle_with_readback(&source, &config, &clif_target, &Memory::new());
    let oracle_cells_metal =
        run_oracle_with_readback(&source, &config, &metal_target, &Memory::new());

    // Execute real Cranelift compiled CPU KIR.
    let compiled = compile_lane_stage(&clif_prog, &clif_target, 0).expect("compile clif prep");
    let mut scratch_bytes = vec![0xAAu8; 30 * 8];
    run_clif_prep(&compiled, &mut [], &mut scratch_bytes, 30);
    let clif_cells: Vec<i64> = scratch_bytes
        .chunks_exact(8)
        .map(|chunk| i64::from_le_bytes(chunk.try_into().expect("8 bytes")))
        .collect();

    let expected = dials_expected_cells_reference();
    assert_eq!(clif_cells.as_slice(), &expected);
    assert_eq!(oracle_cells_clif.as_slice(), &expected);
    assert_eq!(oracle_cells_metal.as_slice(), &expected);

    // Confirm negative pair entries exist and match.
    assert!(
        expected[9..].iter().any(|&v| v < 0),
        "expected negative pair entries in Dials 30-cell control"
    );

    // Reconstruct all 18 Dials point scores and compare against direct evaluation.
    let a_vals = [0i64, 2, 1];
    let b_vals = [0i64, 1, 3];
    let c_vals = [0i64, 2];
    for (ia, &a) in a_vals.iter().enumerate() {
        for (ib, &b) in b_vals.iter().enumerate() {
            for (ic, &c) in c_vals.iter().enumerate() {
                let r1 = a + b + c - 4;
                let r2 = 2 * a - b + 2 * c - 1;
                let direct = r1 * r1 + r2 * r2;
                let factored = reconstruct_dials_score(&clif_cells, ia, ib, ic);
                assert_eq!(
                    factored, direct,
                    "score mismatch at ({ia}, {ib}, {ic}) = ({a}, {b}, {c})"
                );
            }
        }
    }
}

fn two_row_runtime_plan() -> MirDeviceSpaceFactorPlan {
    let mut plan = dials_scalar_plan(MirDeviceIntWidth::I64);
    plan.captures = vec![
        MirDeviceFactorCapture {
            id: MirFactorCaptureId(0),
            term_capture_index: 0,
            param_local: MirLocalId(10),
            kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
                rank: 1,
                elem_width: MirDeviceIntWidth::I64,
                shape: vec![2],
            },
        },
        MirDeviceFactorCapture {
            id: MirFactorCaptureId(1),
            term_capture_index: 1,
            param_local: MirLocalId(11),
            kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
                rank: 2,
                elem_width: MirDeviceIntWidth::I64,
                shape: vec![2, 3],
            },
        },
    ];
    plan
}

fn two_row_reference_cells(targets: [i64; 2], w_a: [[i64; 3]; 2]) -> [i64; 30] {
    let b_vals = [0i64, 1, 3];
    let c_vals = [0i64, 2];
    let mut out = [0i64; 30];
    for r in 0..2 {
        let cr = -targets[r];
        out[0] += cr * cr;
        for ia in 0..3 {
            let ua = w_a[r][ia];
            out[1 + ia] += ua * ua + 2 * cr * ua;
        }
        for (ib, &b) in b_vals.iter().enumerate() {
            let ub = b;
            out[4 + ib] += ub * ub + 2 * cr * ub;
        }
        for (ic, &c) in c_vals.iter().enumerate() {
            let uc = -c;
            out[7 + ic] += uc * uc + 2 * cr * uc;
        }
        for ia in 0..3 {
            for (ib, &b) in b_vals.iter().enumerate() {
                out[9 + ia * 3 + ib] += 2 * w_a[r][ia] * b;
            }
        }
        for ia in 0..3 {
            for (ic, &c) in c_vals.iter().enumerate() {
                out[18 + ia * 2 + ic] += 2 * w_a[r][ia] * (-c);
            }
        }
        for (ib, &b) in b_vals.iter().enumerate() {
            for (ic, &c) in c_vals.iter().enumerate() {
                out[24 + ib * 2 + ic] += 2 * b * (-c);
            }
        }
    }
    out
}

#[test]
fn space_opt_6_2_two_row_runtime_targets_and_repeated_invocation_no_stale_storage() {
    let plan = two_row_runtime_plan();
    let mut axis_atoms = BTreeMap::new();
    axis_atoms.insert(
        0,
        vec![SpaceOptRowAtom::AxisTensorRead {
            capture: MirFactorCaptureId(1),
            row_dim: 0,
            axis_dim: 1,
            mode: MirDeviceRowAxisIndexMode::CoordinatePosition,
            coeff: 1,
        }],
    );
    axis_atoms.insert(1, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    axis_atoms.insert(2, vec![SpaceOptRowAtom::AxisValue { coeff: -1 }]);

    let source = SpaceOptPrepSource::RowResiduals {
        plan,
        capture_names: vec!["targets".to_owned(), "w_a".to_owned()],
        row_extent: 2,
        scalar_constant: 0,
        residuals: vec![SpaceOptRowResidual {
            weight: None,
            constant_atoms: vec![SpaceOptRowConstAtom::RowTensorRead {
                capture: MirFactorCaptureId(0),
                row_dim: 0,
                coeff: -1,
            }],
            axis_atoms,
        }],
    };
    let config = SpaceOptPrepConfig::new("two_row_prep", 4096);
    let clif_target = Target::cranelift();
    let (program, layout) =
        build_factor_prep_program(&source, &config, &clif_target).expect("two-row prep builds");
    assert_eq!(layout.logical_cell_count, 30);

    // Compile ONCE for Cranelift CPU KIR.
    let compiled = compile_lane_stage(&program, &clif_target, 0).expect("compile two-row prep");

    let w_a = [[1i64, -2, 5], [3, 0, -4]];
    let w_a_bytes: Vec<u8> = w_a.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();

    // Poison scratch buffer before Run #1.
    let poison: i64 = i64::from_ne_bytes(0xDEAD_BEEF_CAFE_BABEu64.to_ne_bytes());
    let mut scratch_bytes: Vec<u8> = std::iter::repeat_n(poison, 30)
        .flat_map(i64::to_le_bytes)
        .collect();

    // Run #1: targets = [4, 7]
    let targets_1 = [4i64, 7];
    let targets_1_bytes: Vec<u8> = targets_1.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut buffers_1 = [
        ("targets", targets_1_bytes.clone(), false),
        ("w_a", w_a_bytes.clone(), false),
    ];
    run_clif_prep(&compiled, &mut buffers_1, &mut scratch_bytes, 30);
    let got_1: Vec<i64> = scratch_bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect();
    let exp_1 = two_row_reference_cells(targets_1, w_a);
    assert_eq!(got_1.as_slice(), &exp_1);

    // Also verify Run #1 via radix_kir_oracle.
    let oracle_mem_1 = Memory::new()
        .with_buffer(
            "targets",
            Buffer::from_bytes(ScalarType::I64, targets_1_bytes),
        )
        .with_buffer(
            "w_a",
            Buffer::from_bytes(ScalarType::I64, w_a_bytes.clone()),
        );
    let oracle_1 = run_oracle_with_readback(&source, &config, &clif_target, &oracle_mem_1);
    assert_eq!(oracle_1.as_slice(), &exp_1);

    // Verify all 18 reconstructed scores for Run #1.
    let b_vals = [0i64, 1, 3];
    let c_vals = [0i64, 2];
    for ia in 0..3 {
        for (ib, &b) in b_vals.iter().enumerate() {
            for (ic, &c) in c_vals.iter().enumerate() {
                let mut direct = 0i64;
                for r in 0..2 {
                    let res = w_a[r][ia] + b - c - targets_1[r];
                    direct += res * res;
                }
                assert_eq!(reconstruct_dials_score(&got_1, ia, ib, ic), direct);
            }
        }
    }

    // Run #2: reuse EXACT SAME compiled CPU KIR stage and EXACT SAME scratch buffer with targets = [-3, 11]
    let targets_2 = [-3i64, 11];
    let targets_2_bytes: Vec<u8> = targets_2.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut buffers_2 = [
        ("targets", targets_2_bytes.clone(), false),
        ("w_a", w_a_bytes.clone(), false),
    ];
    run_clif_prep(&compiled, &mut buffers_2, &mut scratch_bytes, 30);
    let got_2: Vec<i64> = scratch_bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect();
    let exp_2 = two_row_reference_cells(targets_2, w_a);
    assert_eq!(got_2.as_slice(), &exp_2);
    assert_ne!(
        got_1, got_2,
        "repeated invocation must overwrite prior table"
    );

    for ia in 0..3 {
        for (ib, &b) in b_vals.iter().enumerate() {
            for (ic, &c) in c_vals.iter().enumerate() {
                let mut direct = 0i64;
                for r in 0..2 {
                    let res = w_a[r][ia] + b - c - targets_2[r];
                    direct += res * res;
                }
                assert_eq!(reconstruct_dials_score(&got_2, ia, ib, ic), direct);
            }
        }
    }
}

#[test]
fn space_opt_6_2_uneven_final_workgroup_writes_no_padding_and_rejects_bad_width_or_budget() {
    let plan = dials_scalar_plan(MirDeviceIntWidth::I64);
    let source = SpaceOptPrepSource::FromMirPlan {
        plan: plan.clone(),
        capture_names: Vec::new(),
    };

    // Uneven workgroups: 64 and 16 on Metal (30 cells -> 1 or 2 workgroups, 34 or 2 padded lanes).
    for wg in [64u32, 16u32] {
        let mut cfg = SpaceOptPrepConfig::new("uneven_metal", 4096);
        cfg.workgroup_x_override = Some(wg);
        let oracle_cells =
            run_oracle_with_readback(&source, &cfg, &Target::metal(), &Memory::new());
        assert_eq!(oracle_cells.as_slice(), &dials_expected_cells_reference());
    }

    // Uneven workgroup 16 on Cranelift CPU KIR with trailing guard cells 30..64 filled with sentinel.
    let mut clif_cfg = SpaceOptPrepConfig::new("uneven_clif", 4096);
    clif_cfg.workgroup_x_override = Some(16);
    let clif_target = Target::cranelift();
    let (clif_prog, layout) =
        build_factor_prep_program(&source, &clif_cfg, &clif_target).expect("uneven clif builds");
    assert_eq!(layout.workgroup_x, 16);
    assert_eq!(layout.grid_x, 2);

    let compiled = compile_lane_stage(&clif_prog, &clif_target, 0).expect("compile uneven clif");
    let cell_sentinel: i64 = -777_777_777;
    let guard_sentinel: i64 = i64::from_ne_bytes(0x5A5A_5A5A_5A5A_5A5Au64.to_ne_bytes());
    let mut scratch_vec = vec![cell_sentinel; 30];
    scratch_vec.extend(std::iter::repeat_n(guard_sentinel, 34));
    let mut scratch_bytes: Vec<u8> = scratch_vec.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Launch all 64 lanes (2 workgroups * 16 = 32, plus even up to 64 lanes).
    run_clif_prep(&compiled, &mut [], &mut scratch_bytes, 64);
    let after: Vec<i64> = scratch_bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes")))
        .collect();
    assert_eq!(&after[..30], &dials_expected_cells_reference());
    assert!(
        after[30..64].iter().all(|&v| v == guard_sentinel),
        "padded lanes wrote into trailing guard cells: {:?}",
        &after[30..64]
    );

    // Fail-closed validation checks:
    let default_cfg = SpaceOptPrepConfig::new("reject", 4096);
    let metal = Target::metal();

    // 1. Empty extents
    let mut empty_ext = plan.clone();
    empty_ext.ordered_extents.clear();
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: empty_ext,
                capture_names: Vec::new(),
            },
            &default_cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::EmptyExtents)
    ));

    // 2. Zero extent
    let mut zero_ext = plan.clone();
    zero_ext.ordered_extents[1] = 0;
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: zero_ext,
                capture_names: Vec::new(),
            },
            &default_cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::InvalidExtent { axis: 1, extent: 0 })
    ));

    // 3. Rejected widths: table_cell_width = I64 > accumulator_width = I32
    let mut cell_gt_acc = plan.clone();
    cell_gt_acc.accumulator_width = MirDeviceIntWidth::I32;
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: cell_gt_acc,
                capture_names: Vec::new(),
            },
            &default_cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::UnsupportedWidth { .. })
    ));

    // 4. device_max_bits = 32 with I64
    let mut dev32 = plan.clone();
    dev32.device_max_bits = 32;
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: dev32,
                capture_names: Vec::new(),
            },
            &default_cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::UnsupportedWidth { .. })
    ));

    // 5. device_max_bits = 128
    let mut dev128 = plan.clone();
    dev128.device_max_bits = 128;
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: dev128,
                capture_names: Vec::new(),
            },
            &default_cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::UnsupportedWidth { .. })
    ));

    // 6. Insufficient scratch budget (232 < 240 bytes)
    let tight_cfg = SpaceOptPrepConfig::new("tight", 232);
    assert!(matches!(
        build_factor_prep_program(&source, &tight_cfg, &metal),
        Err(SpaceOptPrepError::ScratchBudgetExceeded {
            required_bytes: 240,
            budget_bytes: 232
        })
    ));

    // 7. Reversed / duplicate pair
    let mut dup_pair = plan.clone();
    dup_pair.pairs[1].left_axis = 0;
    dup_pair.pairs[1].right_axis = 1;
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: dup_pair,
                capture_names: Vec::new(),
            },
            &default_cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::InvalidFactorAxis(_))
    ));

    // 8. OOB row_extent > shape[row_dim]
    let oob_plan = two_row_runtime_plan();
    let oob_source = SpaceOptPrepSource::RowResiduals {
        plan: oob_plan,
        capture_names: vec!["targets".to_owned(), "w_a".to_owned()],
        row_extent: 3,
        scalar_constant: 0,
        residuals: vec![SpaceOptRowResidual {
            weight: Some(SpaceOptRowWeight::Constant(1)),
            constant_atoms: vec![SpaceOptRowConstAtom::RowTensorRead {
                capture: MirFactorCaptureId(0),
                row_dim: 0,
                coeff: -1,
            }],
            axis_atoms: BTreeMap::new(),
        }],
    };
    assert!(matches!(
        build_factor_prep_program(&oob_source, &default_cfg, &metal),
        Err(SpaceOptPrepError::InvalidRowSum(_))
    ));
}

#[test]
fn space_opt_6_2_i32_range_scalar_capture_and_weighted_row_residuals() {
    // 2D space [3, 2]: axis 0 is Range(-1, step=2, len=3) -> [-1, 1, 3];
    // axis 1 is ExplicitValues([0, 1]) -> valid for AxisValue indexing into [2, 2] tensor.
    let cb = 4u64;
    let plan = MirDeviceSpaceFactorPlan {
        op: MirDeviceSpaceExtremumOp::Min,
        tie_break: MirDeviceTieBreak::FirstDeclarationOrdinal,
        output_binding: MirDeviceOutputBinding::ScalarScore {
            output_width: MirDeviceIntWidth::I32,
            has_fallback: false,
        },
        ordered_extents: vec![3, 2],
        coordinate_locals: vec![MirLocalId(0), MirLocalId(1)],
        term_binder: MirLocalId(2),
        axis_domains: vec![
            MirDeviceAxisDomain::Range {
                start: -1,
                step: 2,
                len: 3,
            },
            MirDeviceAxisDomain::ExplicitValues(vec![0, 1]),
        ],
        membership: MirDeviceMembership::Unconstrained,
        captures: vec![
            MirDeviceFactorCapture {
                id: MirFactorCaptureId(0),
                term_capture_index: 0,
                param_local: MirLocalId(10),
                kind: MirDeviceFactorCaptureKind::Scalar {
                    width: MirDeviceIntWidth::I32,
                },
            },
            MirDeviceFactorCapture {
                id: MirFactorCaptureId(1),
                term_capture_index: 1,
                param_local: MirLocalId(11),
                kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
                    rank: 1,
                    elem_width: MirDeviceIntWidth::I32,
                    shape: vec![2],
                },
            },
        ],
        table_cell_width: MirDeviceIntWidth::I32,
        accumulator_width: MirDeviceIntWidth::I32,
        device_max_bits: 32,
        proven_score_range: MirDeviceIntRange { lo: -200, hi: 200 },
        proven_intermediate_hull: MirDeviceIntRange { lo: -200, hi: 200 },
        constant: MirDeviceConstantFactor {
            slice: slice(0, 1, cb),
            terms: vec![
                MirDeviceFactorTerm::Constant { value: 3 },
                MirDeviceFactorTerm::ScalarCapture {
                    capture: MirFactorCaptureId(0),
                    coeff: 2,
                },
                MirDeviceFactorTerm::RowSumTerm {
                    row_extent: 2,
                    row_tensor_capture: MirFactorCaptureId(1),
                    row_dim: 0,
                    axis_dim: None,
                    coeff: -1,
                },
            ],
            proven_range: MirDeviceIntRange { lo: -50, hi: 50 },
        },
        unary: vec![
            MirDeviceUnaryFactor {
                axis: 0,
                extent: 3,
                slice: slice(1, 3, cb),
                terms: vec![
                    MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 1 },
                    MirDeviceFactorTerm::AxisByScalarCapture {
                        axis: 0,
                        capture: MirFactorCaptureId(0),
                        coeff: -1,
                    },
                ],
                proven_range: MirDeviceIntRange { lo: -50, hi: 50 },
            },
            MirDeviceUnaryFactor {
                axis: 1,
                extent: 2,
                slice: slice(4, 2, cb),
                terms: vec![MirDeviceFactorTerm::AxisLinear { axis: 1, coeff: 4 }],
                proven_range: MirDeviceIntRange { lo: 0, hi: 4 },
            },
        ],
        pairs: vec![MirDevicePairFactor {
            left_axis: 0,
            right_axis: 1,
            left_extent: 3,
            right_extent: 2,
            slice: slice(6, 6, cb),
            terms: vec![MirDeviceFactorTerm::AxisPairProduct {
                left_axis: 0,
                right_axis: 1,
                coeff: 3,
            }],
            proven_range: MirDeviceIntRange { lo: -9, hi: 9 },
        }],
        scratch: MirDeviceScratchLimits {
            cell_size_bytes: cb,
            alignment_bytes: cb,
            max_scratch_bytes: 1024,
            max_address_bytes: u64::from(u32::MAX),
            logical_cell_count: 12,
            padded_total_bytes: 12 * cb,
        },
    };

    let source = SpaceOptPrepSource::FromMirPlan {
        plan,
        capture_names: vec!["bias".to_owned(), "row_vec".to_owned()],
    };
    let config = SpaceOptPrepConfig::new("i32_from_mir", 1024);
    let metal = Target::metal();
    let clif = Target::cranelift();
    build_factor_prep_program(&source, &config, &metal).expect("i32 metal builds");
    let (clif_prog, layout) =
        build_factor_prep_program(&source, &config, &clif).expect("i32 clif builds");
    assert_eq!(layout.cell_scalar, ScalarType::I32);
    assert_eq!(layout.acc_scalar, ScalarType::I32);

    let mem = Memory::new()
        .with_scalar("bias", radix_kir_oracle::Value::Int(5))
        .with_buffer("row_vec", Buffer::from_i32(&[4, -1]));
    let got = run_oracle_with_readback(&source, &config, &clif, &mem);
    // constant = 3 + 2*5 - (4 + (-1)) = 10
    // unary 0 (x in [-1, 1, 3]): x^2 - 5*x -> [6, -4, -6]
    // unary 1 (y in [0, 1]): 4*y -> [0, 4]
    // pair (0,1): 3*x*y -> [0, -3, 0, 3, 0, 9]
    let expected = [10i64, 6, -4, -6, 0, 4, 0, -3, 0, 3, 0, 9];
    assert_eq!(got.as_slice(), &expected);
    let mut clif_scratch = vec![0x77u8; 12 * 4];
    let compiled = compile_lane_stage(&clif_prog, &clif, 0).expect("compile i32 clif");
    let row_vec_bytes: Vec<u8> = [4i32, -1].iter().flat_map(|v| v.to_le_bytes()).collect();
    run_clif_prep_with_scalars(
        &compiled,
        &mut [("row_vec", row_vec_bytes, false)],
        &[("bias", 5i32.to_le_bytes().to_vec())],
        &mut clif_scratch,
        12,
    );
    let clif_got: Vec<i64> = clif_scratch
        .chunks_exact(4)
        .map(|c| i64::from(i32::from_le_bytes(c.try_into().expect("4 bytes"))))
        .collect();
    assert_eq!(clif_got.as_slice(), &expected);

    // Weighted RowResiduals with AxisValue 2D tensor read and I64->I32 trapping narrowing
    let mut w_plan = dials_scalar_plan(MirDeviceIntWidth::I32);
    w_plan.accumulator_width = MirDeviceIntWidth::I64;
    w_plan.ordered_extents = vec![2, 2];
    w_plan.axis_domains = vec![
        MirDeviceAxisDomain::ExplicitValues(vec![0, 1]),
        MirDeviceAxisDomain::ExplicitValues(vec![0, 1]),
    ];
    w_plan.constant.proven_range = MirDeviceIntRange { lo: -100, hi: 100 };
    w_plan.proven_score_range = MirDeviceIntRange { lo: -400, hi: 400 };
    w_plan.proven_intermediate_hull = MirDeviceIntRange { lo: -400, hi: 400 };
    w_plan.unary = vec![
        MirDeviceUnaryFactor {
            axis: 0,
            extent: 2,
            slice: slice(1, 2, cb),
            terms: vec![],
            proven_range: MirDeviceIntRange { lo: -100, hi: 100 },
        },
        MirDeviceUnaryFactor {
            axis: 1,
            extent: 2,
            slice: slice(3, 2, cb),
            terms: vec![],
            proven_range: MirDeviceIntRange { lo: -100, hi: 100 },
        },
    ];
    w_plan.pairs = vec![MirDevicePairFactor {
        left_axis: 0,
        right_axis: 1,
        left_extent: 2,
        right_extent: 2,
        slice: slice(5, 4, cb),
        terms: vec![],
        proven_range: MirDeviceIntRange { lo: -100, hi: 100 },
    }];
    w_plan.scratch.logical_cell_count = 9;
    w_plan.scratch.padded_total_bytes = 9 * cb;
    w_plan.captures = vec![
        MirDeviceFactorCapture {
            id: MirFactorCaptureId(0),
            term_capture_index: 0,
            param_local: MirLocalId(10),
            kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
                rank: 1,
                elem_width: MirDeviceIntWidth::I32,
                shape: vec![2],
            },
        },
        MirDeviceFactorCapture {
            id: MirFactorCaptureId(1),
            term_capture_index: 1,
            param_local: MirLocalId(11),
            kind: MirDeviceFactorCaptureKind::ReadOnlyTensor {
                rank: 2,
                elem_width: MirDeviceIntWidth::I32,
                shape: vec![2, 2],
            },
        },
    ];
    let mut axis_atoms = BTreeMap::new();
    axis_atoms.insert(
        0,
        vec![SpaceOptRowAtom::AxisTensorRead {
            capture: MirFactorCaptureId(1),
            row_dim: 0,
            axis_dim: 1,
            mode: MirDeviceRowAxisIndexMode::AxisValue,
            coeff: 1,
        }],
    );
    axis_atoms.insert(1, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    let w_src = SpaceOptPrepSource::RowResiduals {
        plan: w_plan,
        capture_names: vec!["weights".to_owned(), "mat".to_owned()],
        row_extent: 2,
        scalar_constant: 5,
        residuals: vec![SpaceOptRowResidual {
            weight: Some(SpaceOptRowWeight::RowTensorRead {
                capture: MirFactorCaptureId(0),
                row_dim: 0,
            }),
            constant_atoms: vec![SpaceOptRowConstAtom::Constant(-1)],
            axis_atoms,
        }],
    };
    let w_cfg = SpaceOptPrepConfig::new("weighted_i32", 1024);
    let w_mem = Memory::new()
        .with_buffer("weights", Buffer::from_i32(&[2, 3]))
        .with_buffer("mat", Buffer::from_i32(&[1, 4, 2, -1]));
    let w_got = run_oracle_with_readback(&w_src, &w_cfg, &clif, &w_mem);
    // sum_{r=0..2} weights[r] * (-1 + mat[r, a] + b)^2 + 5
    // const: 5 + 2*(1) + 3*(1) = 10
    // unary 0: a=0 -> 2*(1 - 2) + 3*(4 - 4) = -2; a=1 -> 2*(16 - 8) + 3*(1 + 2) = 25
    // unary 1: b=0 -> 0; b=1 -> 2*(1 - 2) + 3*(1 - 2) = -5
    // pair (a, b): (0,0)->0, (0,1)->2*2*1*1 + 3*2*2*1 = 16, (1,0)->0, (1,1)->2*2*4*1 + 3*2*(-1)*1 = 10
    assert_eq!(w_got.as_slice(), &[10, -2, 25, 0, -5, 0, 16, 0, 10]);

    let (w_clif_prog, _) = build_factor_prep_program(&w_src, &w_cfg, &clif).expect("w clif builds");
    let w_compiled = compile_lane_stage(&w_clif_prog, &clif, 0).expect("compile w clif");
    let mut w_scratch = vec![0x55u8; 9 * 4];
    let weights_bytes: Vec<u8> = [2i32, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mat_bytes: Vec<u8> = [1i32, 4, 2, -1]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    run_clif_prep_with_scalars(
        &w_compiled,
        &mut [
            ("weights", weights_bytes, false),
            ("mat", mat_bytes.clone(), false),
        ],
        &[],
        &mut w_scratch,
        9,
    );
    let w_clif_got: Vec<i64> = w_scratch
        .chunks_exact(4)
        .map(|c| i64::from(i32::from_le_bytes(c.try_into().expect("4 bytes"))))
        .collect();
    assert_eq!(w_clif_got.as_slice(), &[10, -2, 25, 0, -5, 0, 16, 0, 10]);

    // Transposed 2D tensor read: row_dim = 1, axis_dim = 0 (shape [2, 2] indexed [axis, row]).
    let mut trans_atoms = BTreeMap::new();
    trans_atoms.insert(
        0,
        vec![SpaceOptRowAtom::AxisTensorRead {
            capture: MirFactorCaptureId(1),
            row_dim: 1,
            axis_dim: 0,
            mode: MirDeviceRowAxisIndexMode::CoordinatePosition,
            coeff: 1,
        }],
    );
    trans_atoms.insert(1, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    let trans_src = SpaceOptPrepSource::RowResiduals {
        plan: w_src.plan().clone(),
        capture_names: vec!["weights".to_owned(), "mat".to_owned()],
        row_extent: 2,
        scalar_constant: 0,
        residuals: vec![SpaceOptRowResidual {
            weight: None,
            constant_atoms: vec![],
            axis_atoms: trans_atoms,
        }],
    };
    let trans_got = run_oracle_with_readback(
        &trans_src,
        &w_cfg,
        &clif,
        &Memory::new()
            .with_buffer("weights", Buffer::from_i32(&[1, 1]))
            .with_buffer("mat", Buffer::from_bytes(ScalarType::I32, mat_bytes)),
    );
    // mat = [[1, 4], [2, -1]]; transposed read [a, r]:
    // a=0 -> [1, 4], a=1 -> [2, -1]; b in [0, 1]
    // const = 0
    // unary 0: a=0 -> 1^2 + 4^2 = 17; a=1 -> 2^2 + (-1)^2 = 5
    // unary 1: b=0 -> 0; b=1 -> 1^2 + 1^2 = 2
    // pair (a, b): (0,0)->0, (0,1)->2*(1*1 + 4*1)=10, (1,0)->0, (1,1)->2*(2*1 + (-1)*1)=2
    assert_eq!(trans_got.as_slice(), &[0, 17, 5, 0, 2, 0, 10, 0, 2]);
}

#[test]
fn space_opt_6_2_rejects_alignment_mismatch_range_overflow_tampered_hull_and_missing_slices() {
    let base = dials_scalar_plan(MirDeviceIntWidth::I64);
    let cfg = SpaceOptPrepConfig::new("reject_extra", 4096);
    let metal = Target::metal();

    // 1. alignment_bytes = 16 != cell_size_bytes = 8
    let mut bad_align = base.clone();
    bad_align.scratch.alignment_bytes = 16;
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: bad_align,
                capture_names: Vec::new(),
            },
            &cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::InvalidAlignment(16))
    ));

    // 2. I64 Range decode intermediate overflow: start = -5e18, step = 5e18, len = 3 (span = 10e18 > i64::MAX)
    let mut i64_range_overflow = base.clone();
    i64_range_overflow.axis_domains[0] = MirDeviceAxisDomain::Range {
        start: -5_000_000_000_000_000_000,
        step: 5_000_000_000_000_000_000,
        len: 3,
    };
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: i64_range_overflow,
                capture_names: Vec::new(),
            },
            &cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::ArithmeticOverflow)
    ));

    // 3. I32 Range decode intermediate overflow: start = -2e9, step = 2e9, len = 3 (span = 4e9 > i32::MAX)
    let mut i32_range_overflow = dials_scalar_plan(MirDeviceIntWidth::I32);
    i32_range_overflow.axis_domains[0] = MirDeviceAxisDomain::Range {
        start: -2_000_000_000,
        step: 2_000_000_000,
        len: 3,
    };
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: i32_range_overflow,
                capture_names: Vec::new(),
            },
            &cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::ArithmeticOverflow)
    ));

    // 4. Tampered proven_score_range (too narrow for re-summed factors)
    let mut bad_score = base.clone();
    bad_score.proven_score_range = MirDeviceIntRange { lo: 0, hi: 5 };
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: bad_score,
                capture_names: Vec::new(),
            },
            &cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::UnsupportedWidth { .. })
    ));

    // 5. Tampered proven_intermediate_hull (too narrow for running prefix sum)
    let mut bad_hull = base.clone();
    bad_hull.proven_intermediate_hull = MirDeviceIntRange { lo: -100, hi: 100 };
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: bad_hull,
                capture_names: Vec::new(),
            },
            &cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::UnsupportedWidth { .. })
    ));

    // 6. Overflowing I32 scalar polynomial intermediate (AxisSquare overflowing i32 with fake proven_range)
    let mut poly_overflow = dials_scalar_plan(MirDeviceIntWidth::I32);
    poly_overflow.axis_domains[0] =
        MirDeviceAxisDomain::ExplicitValues(vec![50_000, 50_001, 50_002]);
    poly_overflow.unary[0].terms = vec![MirDeviceFactorTerm::AxisSquare { axis: 0, coeff: 1 }];
    poly_overflow.unary[0].proven_range = MirDeviceIntRange { lo: 0, hi: 10 };
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::FromMirPlan {
                plan: poly_overflow,
                capture_names: Vec::new(),
            },
            &cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::UnsupportedWidth { .. })
    ));

    // 7. RowResiduals missing unary slice
    let mut missing_unary_plan = two_row_runtime_plan();
    missing_unary_plan.unary.pop(); // remove axis 2 unary
    missing_unary_plan.pairs.clear();
    let mut cursor = 1u64;
    for u in &mut missing_unary_plan.unary {
        u.slice = slice(cursor, u.extent, 8);
        cursor += u.extent;
    }
    missing_unary_plan.scratch.logical_cell_count = cursor;
    missing_unary_plan.scratch.padded_total_bytes = cursor * 8;
    let mut missing_u_atoms = BTreeMap::new();
    missing_u_atoms.insert(2, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::RowResiduals {
                plan: missing_unary_plan,
                capture_names: vec!["targets".to_owned(), "w_a".to_owned()],
                row_extent: 2,
                scalar_constant: 0,
                residuals: vec![SpaceOptRowResidual {
                    weight: None,
                    constant_atoms: vec![],
                    axis_atoms: missing_u_atoms,
                }],
            },
            &cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::InvalidFactorAxis(_))
    ));

    // 8. RowResiduals missing pair slice
    let mut missing_pair_plan = two_row_runtime_plan();
    missing_pair_plan.pairs.pop(); // remove (1, 2) pair
    let mut p_cursor = 9u64;
    for p in &mut missing_pair_plan.pairs {
        p.slice = slice(p_cursor, p.left_extent * p.right_extent, 8);
        p_cursor += p.left_extent * p.right_extent;
    }
    missing_pair_plan.scratch.logical_cell_count = p_cursor;
    missing_pair_plan.scratch.padded_total_bytes = p_cursor * 8;
    let mut missing_p_atoms = BTreeMap::new();
    missing_p_atoms.insert(1, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    missing_p_atoms.insert(2, vec![SpaceOptRowAtom::AxisValue { coeff: 1 }]);
    assert!(matches!(
        build_factor_prep_program(
            &SpaceOptPrepSource::RowResiduals {
                plan: missing_pair_plan,
                capture_names: vec!["targets".to_owned(), "w_a".to_owned()],
                row_extent: 2,
                scalar_constant: 0,
                residuals: vec![SpaceOptRowResidual {
                    weight: None,
                    constant_atoms: vec![],
                    axis_atoms: missing_p_atoms,
                }],
            },
            &cfg,
            &metal,
        ),
        Err(SpaceOptPrepError::InvalidFactorAxis(_))
    ));
}
