//! The rope recipe's spec builders: literal and run-time specs build and
//! validate on the CPU target and Metal text, and a plan/call disagreement
//! refuses by variant.

use crate::CollectionKernelPlan;
use crate::LowerError;
use crate::kernel_plan::{PlanDim, RopePlan};
use crate::recipes::{RopeOperand, RopeOperands, rope_spec};
use crate::rope::{RopeParam, RopeScalar, RopeSpec, build};
use radix_kir::{Determinism, KernelTier, ScalarType, Size, Target};
use radix_mir::abi;
use std::collections::BTreeMap;

fn base_spec(rotate_half: bool) -> RopeSpec {
    RopeSpec {
        name: "rope_test".into(),
        rotate_half,
        rows: Size::lit(4),
        width: Size::lit(16),
        dim: RopeScalar::Literal(8),
        pos: RopeScalar::Literal(3),
        params: vec![
            RopeParam::Input("x".into(), ScalarType::F32),
            RopeParam::Table("t".into(), ScalarType::F32),
            RopeParam::Output("y".into(), ScalarType::F32),
        ],
        elem: ScalarType::F32,
        determinism: Determinism::Bounded,
    }
}

fn runtime_spec(rotate_half: bool) -> RopeSpec {
    let mut spec = base_spec(rotate_half);
    spec.rows = Size::extent("t", 0);
    spec.width = Size::extent("x", 1);
    spec.dim = RopeScalar::Binding("d".into());
    spec.pos = RopeScalar::Binding("p".into());
    spec.params = vec![
        RopeParam::Input("x".into(), ScalarType::F32),
        RopeParam::Table("t".into(), ScalarType::F32),
        RopeParam::Scalar("p".into(), ScalarType::I64),
        RopeParam::Scalar("d".into(), ScalarType::I64),
        RopeParam::Output("y".into(), ScalarType::F32),
        RopeParam::Extent {
            buffer: "x".into(),
            axis: 1,
        },
        RopeParam::Extent {
            buffer: "t".into(),
            axis: 0,
        },
    ];
    spec
}

fn builds_and_validates(spec: &RopeSpec) {
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let programs = build(spec, &target, KernelTier::Default)
            .unwrap_or_else(|error| panic!("{}: {error}", spec.name));
        assert_eq!(
            programs.len(),
            1,
            "a rope spec builds one program, no classes"
        );
        for program in &programs {
            radix_kir::validate(program, &target)
                .unwrap_or_else(|errors| panic!("{} on {target:?}: {errors:?}", spec.name));
        }
    }
}

#[test]
fn literal_specs_build_for_both_pairings() {
    for rotate_half in [false, true] {
        builds_and_validates(&base_spec(rotate_half));
    }
}

#[test]
fn runtime_specs_build_for_both_pairings() {
    for rotate_half in [false, true] {
        builds_and_validates(&runtime_spec(rotate_half));
    }
}

/// A rope plan with every extent literal.
fn literal_plan(rotate_half: bool, dim: PlanDim) -> CollectionKernelPlan {
    let dim = match dim {
        PlanDim::Runtime => PlanDim::Runtime,
        PlanDim::Literal(value) => PlanDim::Literal(value),
    };
    CollectionKernelPlan::Rope(RopePlan {
        pos: PlanDim::Literal(3),
        dim,
        width: PlanDim::Literal(16),
        per_row: true,
        rows: PlanDim::Literal(4),
        rotate_half,
    })
}

/// A run-time rope plan: launch-bound width, rows, position and width.
fn runtime_plan(rotate_half: bool) -> CollectionKernelPlan {
    CollectionKernelPlan::Rope(RopePlan {
        pos: PlanDim::Runtime,
        dim: PlanDim::Runtime,
        width: PlanDim::Runtime,
        per_row: true,
        rows: PlanDim::Runtime,
        rotate_half,
    })
}

fn literal_operands(dim: RopeOperand) -> RopeOperands {
    RopeOperands {
        input: 0,
        output: 2,
        table: 1,
        pos: RopeOperand::Literal(3),
        dim,
        width_axis: 1,
        table_count: 4 * (8 / 2) * 3,
    }
}

fn elems() -> BTreeMap<u32, ScalarType> {
    BTreeMap::from([
        (0, ScalarType::F32),
        (1, ScalarType::F32),
        (2, ScalarType::F32),
        (3, ScalarType::I64),
        (4, ScalarType::I64),
    ])
}

#[test]
fn a_literal_plan_dim_against_a_bound_operand_is_a_shape_error() {
    let error = rope_spec(
        "mismatch",
        &literal_plan(false, PlanDim::Literal(8)),
        &literal_operands(RopeOperand::Binding(3)),
        &elems(),
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, LowerError::Shape { .. }),
        "expected Shape, got {error:?}"
    );
}

#[test]
fn a_literal_plan_and_call_agreeing_builds() {
    let spec = rope_spec(
        "rope_literal",
        &literal_plan(false, PlanDim::Literal(8)),
        &literal_operands(RopeOperand::Literal(8)),
        &elems(),
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("literal agreement refused: {error}"));
    assert!(!spec.rotate_half);
    assert_eq!(spec.dim, RopeScalar::Literal(8));
    // A literal width and rows bind no extent, and a literal dim and pos no
    // scalar: the params are the three buffers alone.
    assert_eq!(
        spec.params,
        vec![
            RopeParam::Input("b0".into(), ScalarType::F32),
            RopeParam::Table("b1".into(), ScalarType::F32),
            RopeParam::Output("b2".into(), ScalarType::F32),
        ]
    );
    builds_and_validates(&spec);
}

#[test]
fn a_runtime_plan_maps_extents_and_scalars() {
    for rotate_half in [false, true] {
        let operands = RopeOperands {
            input: 0,
            output: 2,
            table: 1,
            pos: RopeOperand::Binding(4),
            dim: RopeOperand::Binding(3),
            width_axis: 1,
            table_count: abi::RUNTIME_SHAPED_ELEMENT_COUNT,
        };
        let spec = rope_spec(
            "rope_runtime",
            &runtime_plan(rotate_half),
            &operands,
            &elems(),
            Determinism::Bounded,
        )
        .unwrap_or_else(|error| panic!("run-time agreement refused: {error}"));
        assert_eq!(spec.rotate_half, rotate_half);
        // The run-time width is the input's last axis; the run-time row
        // count the table's first axis.
        assert_eq!(spec.width, Size::extent("b0", 1));
        assert_eq!(spec.rows, Size::extent("b1", 0));
        assert_eq!(spec.dim, RopeScalar::Binding("b3".into()));
        assert_eq!(spec.pos, RopeScalar::Binding("b4".into()));
        builds_and_validates(&spec);
    }
}

#[test]
fn a_table_count_that_does_not_hold_the_plan_is_a_shape_error() {
    let mut operands = literal_operands(RopeOperand::Literal(8));
    operands.table_count = 4 * 8 * 3; // a `[rows, dim, 3]` count, not `[rows, dim/2, 3]`
    let error = rope_spec(
        "mismatch",
        &literal_plan(false, PlanDim::Literal(8)),
        &operands,
        &elems(),
        Determinism::Bounded,
    )
    .unwrap_err();
    assert!(
        matches!(error, LowerError::Shape { .. }),
        "expected Shape, got {error:?}"
    );
}

#[test]
fn rope_oracle_parity_odd_width_and_empty_dim() {
    for elem in [ScalarType::F32, ScalarType::F64] {
        for rotate_half in [false, true] {
            for dim in [0_usize, 4, 8] {
                // Run-time odd, run-time even, literal odd and literal even
                // widths: four different pair/unit shapes.
                for (width, literal_width) in [(8_usize, false), (9, false), (9, true), (10, true)]
                {
                    oracle_parity(29, width, literal_width, dim, elem, rotate_half);
                }
            }
        }
    }
}

#[test]
fn rope_oracle_parity_a_row_wider_than_a_workgroup() {
    // A row of 260 pairs: a row workgroup walks its pairs in `ROPE_LANES`
    // chunks. The literal even case splits the pairs across workgroups.
    for elem in [ScalarType::F32, ScalarType::F64] {
        for rotate_half in [false, true] {
            oracle_parity(3, 520, false, 512, elem, rotate_half);
            oracle_parity(3, 260, true, 256, elem, rotate_half);
        }
    }
}

/// Build `spec`'s program, run it over a synthetic row set and compare every
/// output element against the scalar reference.
fn oracle_parity(
    rows: usize,
    width: usize,
    literal_width: bool,
    dim: usize,
    elem: ScalarType,
    rotate_half: bool,
) {
    use radix_kir_oracle::{Buffer, Memory, Value, run};

    let mut spec = runtime_spec(rotate_half);
    if literal_width {
        spec.width = Size::lit(width as u64);
    }
    spec.elem = elem;
    for param in &mut spec.params {
        match param {
            RopeParam::Input(_, ty) | RopeParam::Output(_, ty) | RopeParam::Table(_, ty) => {
                *ty = elem
            }
            _ => {}
        }
    }
    let program = build(&spec, &Target::cranelift(), KernelTier::Default)
        .unwrap()
        .remove(0);
    let x: Vec<f64> = (0..rows * width).map(|i| (i as f64 - 70.0) / 4.0).collect();
    let table: Vec<f64> = (0..rows * (dim / 2))
        .flat_map(|i| {
            [
                99.0,
                if i % 2 == 0 { 0.5 } else { 1.0 },
                if i % 2 == 0 { 1.0 } else { -0.5 },
            ]
        })
        .collect();
    let encode = |values: &[f64]| -> Buffer {
        match elem {
            ScalarType::F32 => {
                Buffer::from_f32(&values.iter().map(|v| *v as f32).collect::<Vec<_>>())
            }
            _ => Buffer::from_bytes(elem, values.iter().flat_map(|v| v.to_le_bytes()).collect()),
        }
    };
    let mut expected = x.clone();
    for r in 0..rows {
        for k in 0..dim / 2 {
            let (a, b) = if rotate_half {
                (k, k + dim / 2)
            } else {
                (2 * k, 2 * k + 1)
            };
            let (cos, sin) = (
                table[(r * (dim / 2) + k) * 3 + 1],
                table[(r * (dim / 2) + k) * 3 + 2],
            );
            expected[r * width + a] = x[r * width + a] * cos - x[r * width + b] * sin;
            expected[r * width + b] = x[r * width + a] * sin + x[r * width + b] * cos;
        }
    }
    let mut memory = Memory::new()
        .with_buffer("x", encode(&x))
        .with_buffer("t", encode(&table))
        .with_buffer("y", Buffer::zeroed(elem, x.len()))
        .with_extent("x", 1, width as u64)
        .with_extent("t", 0, rows as u64)
        .with_scalar("d", Value::Int(dim as i128))
        .with_scalar("p", Value::Int(0));
    let execution = run(&program, &mut memory).unwrap();
    assert!(
        execution.fault.is_none(),
        "{elem:?} {rotate_half} {dim}: {:?}",
        execution.fault
    );
    assert_eq!(
        memory.buffer("y").unwrap().bytes(),
        encode(&expected).bytes(),
        "{elem:?} {rotate_half} {dim} width={width}"
    );
}

#[test]
fn literal_dim_outside_u32_refuses() {
    let mut spec = base_spec(false);
    spec.dim = RopeScalar::Literal(u64::from(u32::MAX) + 1);
    assert!(matches!(
        build(&spec, &Target::cranelift(), KernelTier::Default),
        Err(LowerError::Shape { .. })
    ));
}

#[test]
fn owned_stripes_cover_the_output() {
    use radix_kir::StageSpan;
    // (width, rotate_half, units, bytes per unit): an even consecutive width
    // splits into pair runs, an odd one into rows, and half pairing into
    // element runs.
    for (width, half, units, bytes_per_unit) in [
        (10_u64, false, 2_u64, 1024_u64),
        (9, false, 29, 36),
        (7, false, 29, 28),
        (10, true, 3, 512),
        (9, true, 3, 512),
    ] {
        let mut spec = base_spec(half);
        spec.rows = Size::lit(29);
        spec.width = Size::lit(width);
        let program = build(&spec, &Target::cranelift(), KernelTier::Default)
            .unwrap()
            .remove(0);
        assert_eq!(
            program.stages[0].launch.grid[0].fold().unwrap(),
            Size::lit(units)
        );
        let StageSpan::SplitWorkgroups { owned, .. } = &program.stages[0].span else {
            panic!("expected split workgroups")
        };
        assert_eq!(
            owned[0].bytes_per_unit.fold().unwrap(),
            Size::lit(bytes_per_unit)
        );
        let total = owned[0].total_bytes.fold().unwrap();
        assert_eq!(total, Size::lit(29 * width * 4));
        // Ascending units tile the output: every unit but the last owns its
        // whole stripe, and the last is the only one clipped.
        assert!(units * bytes_per_unit >= 29 * width * 4);
        assert!((units - 1) * bytes_per_unit < 29 * width * 4);
    }
}

#[test]
fn profile_lowers_shaped_rope_kernels_for_nvptx_and_metal() {
    use radix_kir_oracle::{Buffer, Memory, run};
    use radix_module::codegen::Target as CodegenTarget;
    use radix_module::driver::{Config, Session};
    use radix_module::mir::{MirLoweringOptions, lower_analyzed_unit};
    use radix_module::program::analyze_prepared_program_name;

    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel rope_q(tf32[8, 256] x, tf32[8, 32, 3] table) → tf32[8, 256] {
    return x.rope<size 64>(0, table)
}

@ public
kernel rope_k(tf32[8, 128] x, tf32[8, 32, 3] table) → tf32[8, 128] {
    return x.rope<size 64>(0, table)
}

@ public
kernel rope_q_half(tf32[8, 256] x, tf32[8, 32, 3] table) → tf32[8, 256] {
    return x.rope<size 64, via half>(0, table)
}

@ public
kernel rope_k_half(tf32[8, 128] x, tf32[8, 32, 3] table) → tf32[8, 128] {
    return x.rope<size 64, via half>(0, table)
}
"#;
    let unit = analyze_prepared_program_name(
        &Session::new(Config::default().with_target(CodegenTarget::HirTypeScript)),
        "shaped-rope-profile.fab",
        source,
    )
    .unwrap_or_else(|errors| panic!("analysis: {errors:?}"));
    let lowered = lower_analyzed_unit(unit.application_view(), MirLoweringOptions::default())
        .expect("lowering");
    let (device, _, emissions) = crate::device_program::build_device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        None,
        crate::device_program::DeviceProgramLifetime::SingleRun,
        &lowered.device_function_metadata,
        &crate::device_program::DeviceProgramBuildOptions::default(),
        None,
    )
    .expect("device program");
    assert_eq!(device.kernels.len(), 4, "expected all four rope kernels");

    for target in [Target::nvptx_sm80(), Target::metal(), Target::cranelift()] {
        for (kernel, emission) in device.kernels.iter().zip(&emissions) {
            assert!(
                matches!(kernel.plan, CollectionKernelPlan::Rope(_)),
                "expected rope plan for {}, got {:?}",
                kernel.entry,
                kernel.plan
            );
            let programs = crate::profile::lower_kernel(
                &lowered.validated,
                &lowered.device_function_metadata,
                kernel,
                emission,
                &target,
                Determinism::Bounded,
            )
            .unwrap_or_else(|error| {
                panic!("profile lower {} on {target:?}: {error}", kernel.entry)
            });
            assert_eq!(programs.len(), 1, "one KIR program per rope kernel");
            radix_kir::validate(&programs[0], &target)
                .unwrap_or_else(|errors| panic!("{} on {target:?}: {errors:?}", kernel.entry));
        }
        if target != Target::cranelift() {
            crate::profile::emit_document(
                &lowered.validated,
                &lowered.device_function_metadata,
                &device.kernels,
                &emissions,
                &target,
                Determinism::Bounded,
            )
            .unwrap_or_else(|refusal| {
                panic!(
                    "emit_document on {target:?} refused {}: {}",
                    refusal.kernel, refusal.reason
                )
            });
        }
    }

    let rows = 8_usize;
    let dim = 64_usize;
    let half = dim / 2;
    let table: Vec<f32> = (0..rows * half)
        .flat_map(|i| {
            let angle = (i as f32) * 0.1;
            [angle, angle.cos(), angle.sin()]
        })
        .collect();
    for (kernel, emission) in device.kernels.iter().zip(&emissions) {
        let CollectionKernelPlan::Rope(plan) = &kernel.plan else {
            panic!("expected rope plan");
        };
        let width = plan.width.literal().expect("literal width") as usize;
        let operands =
            crate::recipes::rope_operands(emission, &kernel.plan).expect("rope operands");
        let input_name = crate::recipes::buffer_name(operands.input);
        let table_name = crate::recipes::buffer_name(operands.table);
        let output_name = crate::recipes::buffer_name(operands.output);
        let x: Vec<f32> = (0..rows * width)
            .map(|i| (i as f32 - 32.0) * 0.25)
            .collect();
        let mut expected = x.clone();
        for r in 0..rows {
            for k in 0..half {
                let (a, b) = if plan.rotate_half {
                    (k, k + half)
                } else {
                    (2 * k, 2 * k + 1)
                };
                let base = (r * half + k) * 3;
                let cos = table[base + 1];
                let sin = table[base + 2];
                expected[r * width + a] = x[r * width + a] * cos - x[r * width + b] * sin;
                expected[r * width + b] = x[r * width + a] * sin + x[r * width + b] * cos;
            }
        }
        let program = crate::profile::lower_kernel(
            &lowered.validated,
            &lowered.device_function_metadata,
            kernel,
            emission,
            &Target::cranelift(),
            Determinism::Bounded,
        )
        .unwrap()
        .remove(0);
        let mut memory = Memory::new()
            .with_buffer(&input_name, Buffer::from_f32(&x))
            .with_buffer(&table_name, Buffer::from_f32(&table))
            .with_buffer(&output_name, Buffer::zeroed(ScalarType::F32, x.len()));
        let execution = run(&program, &mut memory).expect("oracle run");
        assert!(
            execution.fault.is_none(),
            "{}: {:?}",
            kernel.entry,
            execution.fault
        );
        let got = memory.buffer(&output_name).unwrap();
        let expected_buf = Buffer::from_f32(&expected);
        assert_eq!(
            got.bytes(),
            expected_buf.bytes(),
            "oracle mismatch for {} (width={width}, rotate_half={})",
            kernel.entry,
            plan.rotate_half
        );
    }
}
