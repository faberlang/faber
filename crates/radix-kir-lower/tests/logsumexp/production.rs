use std::collections::BTreeMap;

use radix_kir::{Determinism, KernelTier, Param, ScalarType, StageWork, Target, validate};
use radix_kir_lower::device_program_plans::kernel_plan_for_function;
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::logsumexp_recipe::lower_kernel;
use radix_kir_lower::recipes::{Recipe, recipe_of_plan};
use radix_kir_lower::{KernelEmission, LowerError};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_lexer::Span;
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

fn emission(dims: &[u64], axis: usize, vjp: bool) -> (TypeTable, KernelEmission) {
    let mut types = TypeTable::new();
    let cell = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let kept = dims
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != axis)
        .map(|(_, &dim)| dim)
        .collect::<Vec<_>>();
    let mut tensor_ty = |dims: &[u64]| {
        let dims = dims
            .iter()
            .map(|&n| types.intern_index(IndexExpr::Literal(n)))
            .collect();
        let shape = types.intern_index(IndexExpr::Tuple(dims));
        MirType::semantic(types.tensor_with_shape(cell, shape))
    };
    let full = tensor_ty(dims);
    let reduced = tensor_ty(&kept);
    let full_count = dims.iter().product();
    let rows = kept.iter().product();
    let span = Span::default();
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    };
    let place = |local| MirPlace::local(MirLocalId(local));
    let result_ty = if vjp { full } else { reduced };
    let result_count = if vjp { full_count } else { rows };
    let (op, params, mut args) = if vjp {
        (
            MirCollectionOp::TensorLogSumExpVjp,
            vec![param(3, reduced), param(7, full)],
            vec![MirOperand::Place(place(7)), MirOperand::Place(place(3))],
        )
    } else {
        (
            MirCollectionOp::TensorLogSumExp,
            vec![param(7, full)],
            vec![MirOperand::Place(place(7))],
        )
    };
    args.push(MirOperand::Constant(MirConstant::Int(
        i64::try_from(axis).unwrap(),
    )));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals: vec![MirLocal {
            id: MirLocalId(11),
            name: None,
            ty: result_ty,
            mutable: false,
            span,
        }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(place(11)),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(op),
                        args,
                        return_ty: result_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(place(11)))),
                span,
            },
            span,
        }],
        return_ty: result_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, local, element_count, output| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role: if output {
            MirKernelResourceRole::Output
        } else {
            MirKernelResourceRole::Input
        },
        access: if output {
            MirKernelResourceAccess::Write
        } else {
            MirKernelResourceAccess::Read
        },
        element_ty: MirType::semantic(cell),
        element_count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    // Output is physically first; in the VJP the upstream is before logits, too.
    let signature = MirKernelSignature {
        function: function.id,
        input: if vjp {
            resource(1, 3, rows, false)
        } else {
            resource(1, 7, full_count, false)
        },
        extra_inputs: if vjp {
            vec![resource(2, 7, full_count, false)]
        } else {
            vec![]
        },
        output: resource(0, 11, result_count, true),
        extra_outputs: vec![],
        accumulation_buffers: vec![],
        builtin_inputs: vec![],
        called_builtins: vec![],
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: rows,
            y: 1,
            z: 1,
        },
    };
    (
        types,
        KernelEmission {
            function,
            signature,
            types: None,
        },
    )
}

#[test]
fn production_logsumexp_strided_primal_and_vjp_bind_by_operand_identity() {
    let target = Target::cranelift();
    let input = [
        1000., -1000., 2000., 0., 999., -1003., 2000., 2., 998., -1001., 1999., 1., -2000., 4000.,
        -3., 350., -2000., 3999., -1., 352., -2002., 4000., -2., 351.,
    ];
    let upstream = [3., -2., 7., 0.25, -0.5, 11., 0., 2.];
    for vjp in [false, true] {
        let (types, emission) = emission(&[2, 3, 4], 1, vjp);
        let plan = kernel_plan_for_function(
            &emission.function,
            &emission.signature,
            &MirValidationContext::new(&types),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            recipe_of_plan(&plan).unwrap(),
            if vjp {
                Recipe::LogSumExpVjp
            } else {
                Recipe::LogSumExp
            }
        );
        let CollectionKernelPlan::LogSumExp(plan) = plan else {
            panic!("expected logsumexp plan");
        };
        assert_eq!(
            (plan.axis, plan.outer, plan.width, plan.inner, plan.vjp),
            (1, 2, 3, 4, vjp)
        );
        let elems = BTreeMap::from([
            (0, ScalarType::F32),
            (1, ScalarType::F32),
            (2, ScalarType::F32),
        ]);
        let lower = |emission: &KernelEmission, target: &Target| {
            lower_kernel(
                "reduce",
                emission,
                &plan,
                &elems,
                target,
                KernelTier::Default,
                Determinism::Bounded,
            )
        };
        let program = lower(&emission, &target).unwrap();
        validate(&program, &target).unwrap();
        let StageWork::Kernel(kernel) = &program.stages[0].work else {
            panic!("expected kernel");
        };
        assert!(
            matches!(&kernel.params[0], Param::Buffer { name, access: radix_kir::Access::Write, .. } if name == "b0")
        );
        let len = if vjp { input.len() } else { upstream.len() };
        let mut memory = Memory::new().with_buffer("b0", Buffer::zeroed(ScalarType::F32, len));
        memory = if vjp {
            memory
                .with_buffer("b1", Buffer::from_f32(&upstream))
                .with_buffer("b2", Buffer::from_f32(&input))
        } else {
            memory.with_buffer("b1", Buffer::from_f32(&input))
        };
        run(&program, &mut memory).unwrap();
        let got = memory.buffer("b0").unwrap().f32s();
        let clif = run_clif(
            &program,
            &target,
            &input,
            vjp.then_some(upstream.as_slice()),
            len,
            upstream.len(),
        );
        for (row, &dy) in upstream.iter().enumerate() {
            let base = (row / 4) * 12 + row % 4;
            let row_input = [0, 4, 8].map(|offset| f64::from(input[base + offset]));
            let max = row_input.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let shifted = row_input.map(|x| (x - max).exp());
            let sum = shifted.iter().sum::<f64>();
            if vjp {
                for (i, x) in shifted.into_iter().enumerate() {
                    let index = base + i * 4;
                    let expected = f64::from(dy) * x / sum;
                    for actual in [got[index], clif[index]] {
                        assert!(
                            (f64::from(actual) - expected).abs() < 2e-6,
                            "gradient {index}: {actual} != {expected}"
                        );
                    }
                }
            } else {
                let expected = max + sum.ln();
                for actual in [got[row], clif[row]] {
                    assert!(
                        (f64::from(actual) - expected).abs() < 0.0003,
                        "row {row}: {actual} != {expected}"
                    );
                }
            }
        }
        let mut wrong = emission;
        wrong.signature.output.source_local = Some(MirLocalId(7));
        assert!(matches!(
            lower(&wrong, &target),
            Err(LowerError::Shape { .. })
        ));
    }
}

fn run_clif(
    program: &radix_kir::Program,
    target: &Target,
    input: &[f32],
    upstream: Option<&[f32]>,
    len: usize,
    rows: usize,
) -> Vec<f32> {
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    let compiled = compile_lane_stage(program, target, 0).unwrap();
    let mut result = vec![f32::NAN; len];
    let read = |xs: &[f32]| PackedArgRepr {
        read: xs.as_ptr().cast(),
        scratch: std::ptr::null_mut(),
        len: std::mem::size_of_val(xs),
        element: 4,
    };
    let mut args = vec![PackedArgRepr {
        scratch: result.as_mut_ptr().cast(),
        ..read(&result)
    }];
    if let Some(upstream) = upstream {
        args.push(read(upstream));
    }
    args.push(read(input));
    let mut status = [0; 4];
    // The sorted ABI is [result, upstream?, input], all live for the whole row grid.
    unsafe {
        (compiled.entry())(
            0,
            rows as u64,
            args.as_ptr(),
            args.len(),
            status.as_mut_ptr(),
        );
    }
    assert_eq!(status[0], 0, "{status:?}");
    result
}

#[test]
fn production_logsumexp_checks_sizes_and_launch_limits() {
    let oversized = u64::from(u32::MAX) + 1;
    for dims in [[2, 0, 4], [2, oversized, 4], [65_536, 3, 65_536]] {
        let (types, emission) = emission(&dims, 1, false);
        assert!(
            kernel_plan_for_function(
                &emission.function,
                &emission.signature,
                &MirValidationContext::new(&types)
            )
            .is_err()
        );
    }
    let (types, emission) = emission(&[2, 3, 4], 1, false);
    let Some(CollectionKernelPlan::LogSumExp(plan)) = kernel_plan_for_function(
        &emission.function,
        &emission.signature,
        &MirValidationContext::new(&types),
    )
    .unwrap() else {
        panic!("expected plan");
    };
    let mut target = Target::cranelift();
    target.max_grid[0] = 7;
    let elems = BTreeMap::from([(0, ScalarType::F32), (1, ScalarType::F32)]);
    assert!(matches!(
        lower_kernel(
            "reduce",
            &emission,
            &plan,
            &elems,
            &target,
            KernelTier::Default,
            Determinism::Bounded
        ),
        Err(LowerError::Shape { .. })
    ));
}

#[test]
fn production_logsumexp_refuses_misoriented_upstream() {
    let (mut types, mut emission) = emission(&[2, 3, 4], 1, true);
    let cell = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let dims = [4, 2].map(|n| types.intern_index(IndexExpr::Literal(n)));
    let wrong_shape = types.intern_index(IndexExpr::Tuple(dims.to_vec()));
    emission.function.params[0].ty = MirType::semantic(types.tensor_with_shape(cell, wrong_shape));
    let result = kernel_plan_for_function(
        &emission.function,
        &emission.signature,
        &MirValidationContext::new(&types),
    );
    assert!(
        result.is_err(),
        "matching element counts must not hide reversed upstream axes: {result:?}"
    );
}
