//! Staged and standalone row kernels from real MIR emissions lower through the KIR row recipe.
//!
//! A fused row body built with `split_recipes` gives the row stage a bare body the recipe takes,
//! while the elementwise and reduction stages around it keep their own kernels and are refused by
//! name; the same body without the split keeps the row operation and its epilogue in one kernel
//! the recipe refuses (no KIR program may drop the work around the row operation); a standalone
//! row function is one row kernel whether or not recipes split, and its program runs in the
//! oracle to the closed form. The generated cross-entropy companion is split the same way and
//! both its stages execute in the oracle over one shared device memory: the row stage's output
//! buffer is the elementwise tail's input, and both tuple outputs hold the closed form under a
//! non-unit upstream.

#![allow(
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "test arithmetic over small, known shapes; the closed form indexes rows by column"
)]

use radix_kir::{Access, Determinism, KernelTier, Param, Program, ScalarType, Target, validate};
use radix_kir_lower::device_program::{
    BufferId, DeviceProgramBuildOptions, DeviceProgramLifetime, build_device_program_with_emissions,
};
use radix_kir_lower::kernel_plan::RowOpDims;
use radix_kir_lower::lane::{LaneKernel, lower_tensor_kernel};
use radix_kir_lower::recipes::{
    RowOperands, buffer_name, lower_row_kernel, owns_row_kernel, recipe_name, row_operands,
    row_operands_with_prelaunch,
};
use radix_kir_lower::{CollectionKernelPlan, KernelEmission, KernelUnit, LowerError};
use radix_kir_oracle::{Buffer, Memory, Value, run};
use radix_lexer::{Interner, Span};
use radix_mir::device::{
    KernelTier as MirKernelTier, MirCompanionMap, MirDeviceFunctionMetadata,
    MirDeviceFunctionMetadataMap, MirRefusedBackends,
};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirTemp, MirTempId,
    MirValue, MirValueId, MirValueKind,
};
use radix_mir::{
    MirBlock, MirBlockId, MirCollectionOp, MirConstant, MirDeviceRole, MirFunction, MirFunctionId,
    MirFunctionOrigin, MirFunctionVisibility, MirIntrinsic, MirKernelShaderStage, MirLocal,
    MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall,
    MirStatement, MirStatementKind, MirSyntheticFunctionIdentity, MirTerminator, MirTerminatorKind,
    MirType, MirValidationContext, ValidatedMir,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};
use std::collections::BTreeMap;

fn f32(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32))
}

fn rank1_tensor_ty(types: &mut TypeTable, count: u64) -> MirType {
    let f32_id = f32(types).semantic_id();
    let len = types.intern_index(IndexExpr::Literal(count));
    MirType::semantic(types.intern(Type::Tensor(f32_id, len)))
}

fn rank2_tensor_ty(types: &mut TypeTable, dims: [u64; 2]) -> MirType {
    let f32_id = f32(types).semantic_id();
    let dim_ids = dims
        .iter()
        .map(|&dim| types.intern_index(IndexExpr::Literal(dim)))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.intern(Type::Tensor(f32_id, shape)))
}

fn span() -> Span {
    Span::default()
}

fn collection_statement(
    op: MirCollectionOp,
    args: &[u32],
    destination: u32,
    ty: MirType,
) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(destination))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args: args
                    .iter()
                    .map(|&local| MirOperand::Place(MirPlace::local(MirLocalId(local))))
                    .collect(),
                return_ty: ty,
            },
        },
        span: span(),
    }
}

/// `destination ← sum_axis(source, axis)` — the axis reduction that closes the fused row-loss body.
fn axis_sum_statement(source: u32, destination: u32, axis: i64, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(destination))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSumAxis),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(source))),
                    MirOperand::Constant(MirConstant::Int(axis)),
                ],
                return_ty: ty,
            },
        },
        span: span(),
    }
}

/// Assemble a single-block compute function from named locals, params and statements.
#[allow(clippy::too_many_arguments)]
fn device_function(
    id: u32,
    interner: &mut Interner,
    name: &str,
    named_locals: &[(u32, &str, MirType)],
    params: &[u32],
    statements: Vec<MirStatement>,
    return_operand: Option<MirOperand>,
    temps: Vec<radix_mir::MirTemp>,
    return_ty: MirType,
    compute: bool,
) -> MirFunction {
    let locals = named_locals
        .iter()
        .map(|&(id, name, ty)| MirLocal {
            id: MirLocalId(id),
            name: Some(interner.intern(name)),
            ty,
            mutable: false,
            span: span(),
        })
        .collect::<Vec<_>>();
    let param_ty = |wanted: u32| {
        named_locals
            .iter()
            .find(|&&(id, _, _)| id == wanted)
            .map_or(return_ty, |&(_, _, ty)| ty)
    };
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: Some(interner.intern(name)),
        params: params
            .iter()
            .map(|&id| MirParam {
                local: MirLocalId(id),
                name: named_locals
                    .iter()
                    .find(|&&(local, _, _)| local == id)
                    .map(|&(_, name, _)| interner.intern(name)),
                ty: param_ty(id),
                mode: MirParamMode::Owned,
                span: span(),
            })
            .collect(),
        locals,
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(return_operand),
                span: span(),
            },
            span: span(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: compute.then_some(MirKernelShaderStage::Compute),
        span: span(),
    }
}

/// Explicit carrier rows for the fixture's compute-stage functions.
fn fixture_metadata(functions: &[MirFunction]) -> MirDeviceFunctionMetadataMap {
    functions
        .iter()
        .filter(|function| function.shader_stage == Some(MirKernelShaderStage::Compute))
        .map(|function| {
            (
                function.id,
                MirDeviceFunctionMetadata {
                    identity: MirSyntheticFunctionIdentity {
                        parent: MirFunctionId(0),
                        ordinal: 0,
                    },
                    role: MirDeviceRole::Kernel,
                    shader_stage: MirKernelShaderStage::Compute,
                    visibility: MirFunctionVisibility::Public,
                    origin: MirFunctionOrigin::Source,
                    lane_domain_local: None,
                    lane_domain_field: None,
                    lane_region_mode: Default::default(),
                    group_outer_axes: None,
                    refused_backends: MirRefusedBackends::default(),
                    width_refusal: None,
                    tier: MirKernelTier::Default,
                    prelaunch: None,
                    symbol_suffix: None,
                    hidden_size_start: None,
                },
            )
        })
        .collect()
}

fn validated(types: &TypeTable, functions: Vec<MirFunction>) -> ValidatedMir<'_> {
    ValidatedMir::new(MirProgram { functions }, MirValidationContext::new(types))
        .expect("the fixture validates")
}

/// The device program of `functions` with each kernel's emission, built with `split_recipes`.
fn build(
    types: &TypeTable,
    interner: &Interner,
    functions: Vec<MirFunction>,
    split_recipes: bool,
) -> (radix_kir_lower::DeviceProgram, Vec<KernelEmission>) {
    let validated = validated(types, functions);
    let mut options = DeviceProgramBuildOptions::default();
    options.split_recipes = split_recipes;
    let (program, _, emissions) = build_device_program_with_emissions(
        &validated,
        interner,
        &MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        &fixture_metadata(&validated.program().functions),
        &options,
        None,
    )
    .expect("the device program builds");
    (program, emissions)
}

/// The row recipe's KIR programs for a bare row kernel, validated on the CPU target.
fn lowered_row_programs(
    unit: &KernelUnit,
    emission: &KernelEmission,
) -> (RowOperands, Vec<Program>) {
    lowered_row_programs_on(unit, emission, &Target::cranelift())
}

/// [`lowered_row_programs`] for another target, validated on it.
fn lowered_row_programs_on(
    unit: &KernelUnit,
    emission: &KernelEmission,
    target: &Target,
) -> (RowOperands, Vec<Program>) {
    let operands = row_operands(emission, &unit.plan).expect("the bare row kernel is taken");
    let elems = BTreeMap::from([
        (operands.input, ScalarType::F32),
        (operands.output, ScalarType::F32),
    ]);
    let programs = lower_row_kernel(
        &unit.entry,
        &unit.plan,
        &operands,
        &elems,
        target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("the row kernel lowers to KIR");
    for program in &programs {
        validate(program, target).unwrap_or_else(|error| panic!("{error:?}"));
    }
    (operands, programs)
}

/// The `(buffer, axis)` extents a program binds from the call, over every stage.
fn extents(program: &Program) -> Vec<(String, u8)> {
    program
        .stages
        .iter()
        .flat_map(|stage| stage.params().iter())
        .filter_map(|param| match param {
            Param::Extent { buffer, axis } => Some((buffer.clone(), *axis)),
            _ => None,
        })
        .collect()
}

/// The buffer names a program binds, over every stage.
fn buffers(program: &Program) -> Vec<String> {
    program
        .stages
        .iter()
        .flat_map(|stage| stage.params().iter())
        .filter_map(|param| match param {
            Param::Buffer { name, .. } => Some(name.clone()),
            _ => None,
        })
        .collect()
}

/// Deterministic values in `[-scale, scale]`.
fn data(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 3.0
        })
        .collect()
}

/// The stable row softmax of `x` with row width `width`.
fn softmax_reference(x: &[f32], width: usize) -> Vec<f64> {
    let mut out = vec![0.0; x.len()];
    for (row, values) in x.chunks(width).enumerate() {
        let top = values
            .iter()
            .map(|v| f64::from(*v))
            .fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = values.iter().map(|v| (f64::from(*v) - top).exp()).sum();
        for (column, v) in values.iter().enumerate() {
            out[row * width + column] = (f64::from(*v) - top).exp() / total;
        }
    }
    out
}

fn close(got: &[f32], want: &[f64], context: &str) {
    assert_eq!(got.len(), want.len(), "{context}");
    for (k, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (f64::from(*g) - w).abs() <= 1e-5 + 1e-4 * w.abs(),
            "{context} element {k}: got {g}, want {w}"
        );
    }
}

/// Run `program` over `x` at the row shape `[rows, width]`, returning its output buffer.
fn run_rows(
    program: &Program,
    operands: &RowOperands,
    rows: u64,
    width: u64,
    x: &[f32],
) -> Vec<f32> {
    let mut memory = Memory::new()
        .with_buffer(&buffer_name(operands.input), Buffer::from_f32(x))
        .with_buffer(
            &buffer_name(operands.output),
            Buffer::zeroed(ScalarType::F32, x.len()),
        );
    for (buffer, axis) in extents(program) {
        let dim = if axis == 0 { rows } else { width };
        memory = memory.with_extent(&buffer, axis, dim);
    }
    let execution = run(program, &mut memory).expect("the row program runs");
    assert_eq!(execution.fault, None);
    memory.buffer(&buffer_name(operands.output)).unwrap().f32s()
}

/// `destination ⇇ literal` — a scalar constant folded into the body.
fn scalar_assign(destination: u32, literal: f64, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(destination)),
            value: MirValue {
                id: MirValueId(destination),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(literal))),
                ty,
                span: span(),
            },
        },
        span: span(),
    }
}

/// A tuple-construct statement binding `locals` into a fresh temp, plus the temp's id.
fn tuple_construct(locals: &[u32], ty: MirType) -> (MirStatement, MirTempId) {
    let temp = MirTempId(0);
    (
        MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::temp(temp),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Tuple,
                    ty,
                    fields: MirAggregateFields::Ordered(
                        locals
                            .iter()
                            .map(|&local| {
                                MirAggregateItem::Operand(MirOperand::Place(MirPlace::local(
                                    MirLocalId(local),
                                )))
                            })
                            .collect(),
                    ),
                },
            },
            span: span(),
        },
        temp,
    )
}

/// The fused row-loss body: `loss = sum_axis(softmax(x) * y, 1)`.
fn row_loss_function(interner: &mut Interner, types: &mut TypeTable) -> MirFunction {
    let r2 = rank2_tensor_ty(types, [4, 4]);
    let r1 = rank1_tensor_ty(types, 4);
    device_function(
        1,
        interner,
        "row_loss",
        &[
            (0, "x", r2),
            (1, "y", r2),
            (2, "probabilities", r2),
            (3, "weighted", r2),
            (4, "loss", r1),
        ],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::TensorSoftmax, &[0], 2, r2),
            collection_statement(MirCollectionOp::TensorMul, &[2, 1], 3, r2),
            axis_sum_statement(3, 4, 1, r1),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
        Vec::new(),
        r1,
        true,
    )
}

/// Stage a computed transpose and its consumer, and execute their shared buffers in the oracle.
#[test]
fn split_transpose_stages_lower_to_kir() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let input_ty = rank2_tensor_ty(&mut types, [2, 3]);
    let output_ty = rank2_tensor_ty(&mut types, [3, 2]);
    let function = device_function(
        1,
        &mut interner,
        "transpose_chain",
        &[
            (0, "x", input_ty),
            (1, "y", input_ty),
            (2, "z", output_ty),
            (3, "sum", input_ty),
            (4, "transposed", output_ty),
            (5, "result", output_ty),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::TensorAdd, &[0, 1], 3, input_ty),
            collection_statement(MirCollectionOp::TensorTranspose, &[3], 4, output_ty),
            collection_statement(MirCollectionOp::TensorMul, &[4, 2], 5, output_ty),
        ],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(5)))),
        Vec::new(),
        output_ty,
        true,
    );
    let (program, emissions) = build(&types, &interner, vec![function], true);
    assert_eq!(program.kernels.len(), 3);
    let x: Vec<f32> = (0..6).map(|i| i as f32).collect();
    let y: Vec<f32> = (0..6).map(|i| (i + 1) as f32).collect();
    let z: Vec<f32> = (0..6).map(|i| (i + 2) as f32).collect();
    let mut device = BTreeMap::new();
    for unit in &program.kernels {
        for resource in &unit.resources {
            device
                .entry(resource.buffer.id)
                .or_insert_with(|| Buffer::zeroed(ScalarType::F32, 6));
        }
    }
    device.insert(
        bound_buffer(&program.kernels[0], emissions[0].signature.input.binding),
        Buffer::from_f32(&x),
    );
    device.insert(
        bound_buffer(
            &program.kernels[0],
            emissions[0].signature.extra_inputs[0].binding,
        ),
        Buffer::from_f32(&y),
    );
    device.insert(
        bound_buffer(
            &program.kernels[2],
            emissions[2].signature.extra_inputs[0].binding,
        ),
        Buffer::from_f32(&z),
    );
    let mut memory = Memory::new();
    for (unit, emission) in program.kernels.iter().zip(&emissions) {
        let validation = MirValidationContext::new(&types);
        let restored = emission
            .types
            .clone()
            .map(radix_types::TypeTable::from_snapshot)
            .transpose()
            .unwrap();
        let scoped = restored.as_ref().map(|types| validation.with_types(types));
        let context = scoped.as_ref().unwrap_or(&validation);
        let lowered = lower_tensor_kernel(
            &LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context,
                domain: Some(0),
                rank: 0,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            },
            &unit.plan,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("each stage lowers");
        validate(&lowered, &Target::cranelift()).expect("each stage validates");
        memory = bind_stage(unit, &lowered, &device, memory);
        assert_eq!(
            run(&lowered, &mut memory).expect("stage executes").fault,
            None
        );
        write_back(unit, &lowered, &memory, &mut device);
    }
    let result = bound_buffer(&program.kernels[2], emissions[2].signature.output.binding);
    let want: Vec<f64> = (0..6)
        .map(|i| {
            let source = (i % 2) * 3 + i / 2;
            f64::from(x[source] + y[source]) * f64::from(z[i])
        })
        .collect();
    close(
        &device[&result].f32s(),
        &want,
        "computed transpose and tail",
    );
}

/// Execute literal stages through the CPU JIT with shared scratch across launches.
fn run_clif(
    program: &Program,
    mut buffers: BTreeMap<String, Vec<u8>>,
) -> BTreeMap<String, Vec<u8>> {
    use radix_kir::{NamedExtents, Type, printer::BindingSource};
    use radix_kir_clif::{PackedArgRepr, kir::compile_lane_stage};
    let extents = NamedExtents::new();
    for scratch in &program.scratch {
        let Type::Scalar(ty) = scratch.elem else {
            panic!("scalar scratch")
        };
        let len = scratch.len.eval(&extents).unwrap() as usize * ty.size_bytes() as usize;
        buffers.insert(scratch.name.clone(), vec![0; len.max(4)]);
    }
    for index in 0..program.stages.len() {
        let compiled = compile_lane_stage(program, &Target::cranelift(), index).unwrap();
        let snapshots = buffers.clone();
        let mut inline: Vec<Vec<u8>> = compiled
            .stage
            .bindings
            .iter()
            .map(|binding| match &binding.source {
                BindingSource::FaultRecord => vec![0; 16],
                BindingSource::Constants(block) => block
                    .pack(|value| match value {
                        radix_kir::ConstantValue::Scalar { name, .. } => {
                            Ok::<_, String>(buffers[name].clone())
                        }
                        radix_kir::ConstantValue::Window(_) => {
                            Ok::<_, String>([0u32.to_le_bytes(), u32::MAX.to_le_bytes()].concat())
                        }
                        other => panic!("unexpected constant {other:?}"),
                    })
                    .unwrap(),
                _ => Vec::new(),
            })
            .collect();
        let mut args = Vec::new();
        for (i, binding) in compiled.stage.bindings.iter().enumerate() {
            let name = match &binding.source {
                BindingSource::Param(param) => Some(param.name()),
                BindingSource::Scratch(name) => Some(name.as_str()),
                _ => None,
            };
            if let Some(name) = name {
                let write = buffers.get_mut(name).unwrap();
                args.push(PackedArgRepr {
                    read: snapshots[name].as_ptr(),
                    scratch: write.as_mut_ptr(),
                    len: write.len(),
                    element: 4,
                });
            } else {
                args.push(PackedArgRepr {
                    read: inline[i].as_ptr(),
                    scratch: inline[i].as_mut_ptr(),
                    len: inline[i].len(),
                    element: 4,
                });
            }
        }
        let (workgroup, grid) = compiled.stage.launch.eval(&extents).unwrap();
        let mut status = [0; 4];
        // SAFETY: all packed buffers and snapshots live until this synchronous call returns.
        unsafe {
            (compiled.entry())(
                0,
                workgroup[0] * grid[0],
                args.as_ptr(),
                args.len(),
                status.as_mut_ptr(),
            )
        };
        assert_eq!(status[0], 0, "{status:?}");
    }
    buffers
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// Computed reduction operands and scalar tails retain their producer bindings.
#[test]
fn scalar_reduction_tail_runs_numerically() {
    for op in [
        MirCollectionOp::Sum,
        MirCollectionOp::TensorMean,
        MirCollectionOp::TensorMax,
        MirCollectionOp::TensorMin,
    ] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let input = rank1_tensor_ty(&mut types, 4);
        let output = f32(&mut types);
        let function = device_function(
            1,
            &mut interner,
            "reduction_chain",
            &[
                (0, "x", input),
                (1, "y", input),
                (2, "bias", output),
                (3, "product", input),
                (4, "reduced", output),
                (5, "result", output),
            ],
            &[0, 1, 2],
            vec![
                collection_statement(MirCollectionOp::TensorMul, &[0, 1], 3, input),
                collection_statement(op, &[3], 4, output),
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(5)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Binary {
                                op: if op == MirCollectionOp::TensorMean {
                                    radix_mir::MirBinOp::Mul
                                } else {
                                    radix_mir::MirBinOp::Add
                                },
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(4))),
                                rhs: if op == MirCollectionOp::TensorMean {
                                    MirOperand::Constant(MirConstant::Float(0.5))
                                } else {
                                    MirOperand::Place(MirPlace::local(MirLocalId(2)))
                                },
                            },
                            ty: output,
                            span: span(),
                        },
                    },
                    span: span(),
                },
            ],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(5)))),
            Vec::new(),
            output,
            true,
        );
        let (program, emissions) = build(&types, &interner, vec![function], true);
        assert_eq!(program.kernels.len(), 1);
        let unit = &program.kernels[0];
        let emission = &emissions[0];
        let validation = MirValidationContext::new(&types);
        let restored = emission
            .types
            .clone()
            .map(radix_types::TypeTable::from_snapshot)
            .transpose()
            .unwrap();
        let scoped = restored.as_ref().map(|types| validation.with_types(types));
        let context = scoped.as_ref().unwrap_or(&validation);
        assert_eq!(emission.signature.input.source_local, Some(MirLocalId(3)));
        assert_eq!(
            emission.signature.extra_inputs[0].source_local,
            Some(MirLocalId(0))
        );
        for target in [Target::cranelift(), Target::metal()] {
            let lowered = lower_tensor_kernel(
                &LaneKernel {
                    name: &unit.entry,
                    function: &emission.function,
                    signature: &emission.signature,
                    context,
                    domain: Some(0),
                    rank: 0,
                    nested_workgroup: None,
                    functions: &[],
                    recoverable: &[],
                    checked_slots: &[],
                },
                &unit.plan,
                &target,
                KernelTier::Default,
                Determinism::Bounded,
            )
            .unwrap_or_else(|error| panic!("{op:?}: {error:?}"));
            validate(&lowered, &target).unwrap();
            if target == Target::cranelift() {
                let output_name = format!("b{}", emission.signature.output.binding);
                let mut memory = Memory::new()
                    .with_buffer(
                        &format!("b{}", emission.signature.input.binding),
                        Buffer::zeroed(ScalarType::F32, 4),
                    )
                    .with_buffer(&output_name, Buffer::zeroed(ScalarType::F32, 1));
                for extra in &emission.signature.extra_inputs {
                    let name = format!("b{}", extra.binding);
                    match extra.source_local {
                        Some(MirLocalId(0)) => {
                            memory =
                                memory.with_buffer(&name, Buffer::from_f32(&[1.0, 2.0, 3.0, 4.0]));
                        }
                        Some(MirLocalId(1)) => {
                            memory =
                                memory.with_buffer(&name, Buffer::from_f32(&[2.0, 3.0, 4.0, 5.0]));
                        }
                        Some(MirLocalId(2)) => {
                            memory = memory.with_scalar(&name, Value::F32(0.5));
                        }
                        other => panic!("unexpected extra_input source_local: {other:?}"),
                    }
                }
                assert_eq!(run(&lowered, &mut memory).unwrap().fault, None);
                let expected = match op {
                    MirCollectionOp::Sum => 40.5,
                    MirCollectionOp::TensorMean => 5.0,
                    MirCollectionOp::TensorMax => 20.5,
                    MirCollectionOp::TensorMin => 2.5,
                    _ => unreachable!(),
                };
                close(
                    &memory.buffer(&output_name).unwrap().f32s(),
                    &[expected],
                    "reduction tail",
                );
                let mut bindings = BTreeMap::from([
                    (
                        format!("b{}", emission.signature.input.binding),
                        bytes(&[0., 0., 0., 0.]),
                    ),
                    (output_name.clone(), bytes(&[0.])),
                ]);
                for extra in &emission.signature.extra_inputs {
                    let name = format!("b{}", extra.binding);
                    match extra.source_local {
                        Some(MirLocalId(0)) => {
                            bindings.insert(name, bytes(&[1., 2., 3., 4.]));
                        }
                        Some(MirLocalId(1)) => {
                            bindings.insert(name, bytes(&[2., 3., 4., 5.]));
                        }
                        Some(MirLocalId(2)) => {
                            bindings.insert(name, bytes(&[0.5]));
                        }
                        other => panic!("unexpected extra_input source_local: {other:?}"),
                    }
                }
                let actual = run_clif(&lowered, bindings);
                let result = f32::from_le_bytes(actual[&output_name][..4].try_into().unwrap());
                close(&[result], &[expected], "clif reduction tail");
            }
        }
    }
}

#[path = "common/row_split_mse_test.rs"]
mod mse_test;

/// Independent gradient results retain their own extents and reads.
#[test]
fn unequal_output_domains_run_numerically() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let large = rank1_tensor_ty(&mut types, 6);
    let small = rank1_tensor_ty(&mut types, 2);
    let tuple = MirType::semantic(types.tuple(vec![large.semantic_id(), small.semantic_id()]));
    let (construct, temp) = tuple_construct(&[2, 3], tuple);
    let function = device_function(
        1,
        &mut interner,
        "unequal_gradients",
        &[
            (0, "large", large),
            (1, "small", small),
            (2, "dlarge", large),
            (3, "dsmall", small),
        ],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::TensorAdd, &[0, 0], 2, large),
            collection_statement(MirCollectionOp::TensorMul, &[1, 1], 3, small),
            construct,
        ],
        Some(MirOperand::Temp(temp)),
        vec![MirTemp {
            id: temp,
            ty: tuple,
            span: span(),
        }],
        tuple,
        true,
    );
    let (program, emissions) = build(&types, &interner, vec![function], true);
    assert_eq!(program.kernels.len(), 1);
    let unit = &program.kernels[0];
    let emission = &emissions[0];
    let validation = MirValidationContext::new(&types);
    let restored = emission
        .types
        .clone()
        .map(radix_types::TypeTable::from_snapshot)
        .transpose()
        .unwrap();
    let scoped = restored.as_ref().map(|types| validation.with_types(types));
    let context = scoped.as_ref().unwrap_or(&validation);
    let lowered = lower_tensor_kernel(
        &LaneKernel {
            name: &unit.entry,
            function: &emission.function,
            signature: &emission.signature,
            context,
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        &unit.plan,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    validate(&lowered, &Target::cranelift()).unwrap();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[1., 2., 3., 4., 5., 6.]))
        .with_buffer("b1", Buffer::from_f32(&[3., 5.]))
        .with_buffer("b2", Buffer::zeroed(ScalarType::F32, 6))
        .with_buffer("b3", Buffer::zeroed(ScalarType::F32, 2));
    assert_eq!(run(&lowered, &mut memory).unwrap().fault, None);
    close(
        &memory.buffer("b2").unwrap().f32s(),
        &[2., 4., 6., 8., 10., 12.],
        "large",
    );
    close(&memory.buffer("b3").unwrap().f32s(), &[9., 25.], "small");
    let actual = run_clif(
        &lowered,
        BTreeMap::from([
            ("b0".into(), bytes(&[1., 2., 3., 4., 5., 6.])),
            ("b1".into(), bytes(&[3., 5.])),
            ("b2".into(), bytes(&[0.; 6])),
            ("b3".into(), bytes(&[0.; 2])),
        ]),
    );
    let floats = |name: &str| {
        actual[name]
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    close(&floats("b2"), &[2., 4., 6., 8., 10., 12.], "clif large");
    close(&floats("b3"), &[9., 25.], "clif small");
}

/// Two reductions consume distinct shaped inputs and publish separate scalar values.
#[test]
fn repeated_reductions_run_numerically() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let first = rank1_tensor_ty(&mut types, 4);
    let second = rank1_tensor_ty(&mut types, 2);
    let scalar = f32(&mut types);
    let tuple = MirType::semantic(types.tuple(vec![scalar.semantic_id(), scalar.semantic_id()]));
    let (construct, temp) = tuple_construct(&[2, 3], tuple);
    let function = device_function(
        1,
        &mut interner,
        "repeated_reductions",
        &[
            (0, "first", first),
            (1, "second", second),
            (2, "a", scalar),
            (3, "b", scalar),
        ],
        &[0, 1],
        vec![
            collection_statement(MirCollectionOp::Sum, &[0], 2, scalar),
            collection_statement(MirCollectionOp::TensorMean, &[1], 3, scalar),
            construct,
        ],
        Some(MirOperand::Temp(temp)),
        vec![MirTemp {
            id: temp,
            ty: tuple,
            span: span(),
        }],
        tuple,
        true,
    );
    let (program, emissions) = build(&types, &interner, vec![function], true);
    assert_eq!(program.kernels.len(), 2);
    for (index, (unit, emission)) in program.kernels.iter().zip(&emissions).enumerate() {
        let validation = MirValidationContext::new(&types);
        let restored = emission
            .types
            .clone()
            .map(radix_types::TypeTable::from_snapshot)
            .transpose()
            .unwrap();
        let scoped = restored.as_ref().map(|types| validation.with_types(types));
        let context = scoped.as_ref().unwrap_or(&validation);
        let lowered = lower_tensor_kernel(
            &LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context,
                domain: Some(0),
                rank: 0,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            },
            &unit.plan,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap_or_else(|e| panic!("{index}: {e:?}"));
        validate(&lowered, &Target::cranelift()).unwrap();
        let (input, expected) = if index == 0 {
            (vec![1., 2., 3., 4.], 10.)
        } else {
            (vec![6., 10.], 8.)
        };
        let input_name = format!("b{}", emission.signature.input.binding);
        let output_name = format!("b{}", emission.signature.output.binding);
        let mut bindings = BTreeMap::from([
            (input_name, bytes(&input)),
            (output_name.clone(), bytes(&[0.])),
        ]);
        for resource in &emission.signature.extra_inputs {
            bindings.insert(format!("b{}", resource.binding), bytes(&[10.]));
        }
        let actual = run_clif(&lowered, bindings);
        let value = f32::from_le_bytes(actual[&output_name][..4].try_into().unwrap());
        close(&[value], &[expected], "repeated reduction");
    }
}

/// Static control-flow expansion preserves repeated reductions over different shapes.
#[test]
fn expanded_reductions_run_numerically() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let first = rank1_tensor_ty(&mut types, 4);
    let second = rank1_tensor_ty(&mut types, 2);
    let scalar = f32(&mut types);
    let mut function = device_function(
        1,
        &mut interner,
        "looped_reductions",
        &[
            (0, "first", first),
            (1, "second", second),
            (2, "a", scalar),
            (3, "b", scalar),
            (4, "result", scalar),
        ],
        &[0, 1],
        Vec::new(),
        None,
        Vec::new(),
        scalar,
        true,
    );
    let block = |id, statements, kind| MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator { kind, span: span() },
        span: span(),
    };
    function.blocks = vec![
        block(0, vec![], MirTerminatorKind::Goto(MirBlockId(1))),
        block(
            1,
            vec![collection_statement(MirCollectionOp::Sum, &[0], 2, scalar)],
            MirTerminatorKind::Goto(MirBlockId(2)),
        ),
        block(
            2,
            vec![
                collection_statement(MirCollectionOp::TensorMean, &[1], 3, scalar),
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(4)),
                        value: MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Binary {
                                op: radix_mir::MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                rhs: MirOperand::Place(MirPlace::local(MirLocalId(3))),
                            },
                            ty: scalar,
                            span: span(),
                        },
                    },
                    span: span(),
                },
            ],
            MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(4))))),
        ),
    ];
    let (program, emissions) = build(&types, &interner, vec![function], true);
    assert_eq!(program.kernels.len(), 3);
    let mut device: BTreeMap<BufferId, Vec<u8>> = BTreeMap::new();
    for unit in &program.kernels {
        for resource in &unit.resources {
            device
                .entry(resource.buffer.id)
                .or_insert_with(|| vec![0; resource.version.element_count as usize * 4]);
        }
    }
    device.insert(
        bound_buffer(&program.kernels[0], emissions[0].signature.input.binding),
        bytes(&[1., 2., 3., 4.]),
    );
    device.insert(
        bound_buffer(&program.kernels[1], emissions[1].signature.input.binding),
        bytes(&[6., 10.]),
    );
    for (unit, emission) in program.kernels.iter().zip(&emissions) {
        let validation = MirValidationContext::new(&types);
        let restored = emission
            .types
            .clone()
            .map(radix_types::TypeTable::from_snapshot)
            .transpose()
            .unwrap();
        let scoped = restored.as_ref().map(|types| validation.with_types(types));
        let context = scoped.as_ref().unwrap_or(&validation);
        let lowered = lower_tensor_kernel(
            &LaneKernel {
                name: &unit.entry,
                function: &emission.function,
                signature: &emission.signature,
                context,
                domain: Some(0),
                rank: 0,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            },
            &unit.plan,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .unwrap();
        validate(&lowered, &Target::cranelift()).unwrap();
        let bindings = unit
            .resources
            .iter()
            .map(|resource| {
                (
                    format!("b{}", resource.binding.binding),
                    device[&resource.buffer.id].clone(),
                )
            })
            .collect();
        let actual = run_clif(&lowered, bindings);
        for resource in &unit.resources {
            if resource.access != radix_mir::MirKernelResourceAccess::Read {
                device.insert(
                    resource.buffer.id,
                    actual[&format!("b{}", resource.binding.binding)].clone(),
                );
            }
        }
    }
    let last = program.kernels.last().unwrap();
    let result = bound_buffer(last, emissions.last().unwrap().signature.output.binding);
    let value = f32::from_le_bytes(device[&result][..4].try_into().unwrap());
    close(&[value], &[18.], "expanded reductions");
}

/// The split row-loss body lowers its row stage through the KIR row recipe: the softmax stage is a
/// bare row kernel the recipe owns over its own buffers and the [4,4] literal shape, while the
/// elementwise and reduction stages around it are refused by name — they are not row kernels.
#[test]
fn split_row_stages_lower_the_row_stage_through_kir() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let function = row_loss_function(&mut interner, &mut types);
    let (program, emissions) = build(&types, &interner, vec![function], true);
    assert_eq!(program.kernels.len(), 3);
    assert_eq!(emissions.len(), 3);
    assert!(matches!(
        program.kernels[0].plan,
        CollectionKernelPlan::RowSoftmax(_)
    ));
    assert!(matches!(
        program.kernels[1].plan,
        CollectionKernelPlan::Elementwise
    ));
    assert!(matches!(
        program.kernels[2].plan,
        CollectionKernelPlan::AxisReduction(_)
    ));
    for (unit, emission) in program.kernels.iter().zip(&emissions) {
        if !matches!(unit.plan, CollectionKernelPlan::RowSoftmax(_)) {
            assert_eq!(
                row_operands(emission, &unit.plan),
                Err(LowerError::NotYet {
                    recipe: recipe_name(&unit.plan)
                }),
                "{} is not a row kernel",
                unit.entry
            );
            assert!(!owns_row_kernel(emission, &unit.plan));
            continue;
        }
        let CollectionKernelPlan::RowSoftmax(plan) = &unit.plan else {
            unreachable!()
        };
        assert!(matches!(
            plan.dims,
            RowOpDims::Literal { rows: 4, width: 4 }
        ));
        let (operands, programs) = lowered_row_programs(unit, emission);
        assert!(
            operands.gamma.is_none()
                && operands.beta.is_none()
                && operands.mask.is_none()
                && operands.epsilon.is_none()
        );
        let x = data(5, 16);
        let reference = softmax_reference(&x, 4);
        for program in &programs {
            let names = buffers(program);
            assert!(
                names.contains(&buffer_name(operands.input)),
                "the row stage reads its own input buffer: {names:?}"
            );
            assert!(
                names.contains(&buffer_name(operands.output)),
                "the row stage writes its own output buffer: {names:?}"
            );
            assert!(extents(program).is_empty(), "the [4,4] shape stays literal");
            let got = run_rows(program, &operands, 4, 4, &x);
            close(
                &got,
                &reference,
                "the staged softmax runs to the closed form",
            );
        }
    }
}

/// The same fused body without the split keeps the row operation and its epilogue in one kernel,
/// and the recipe refuses that body by name: the operation on the result is work a KIR program
/// must not drop, so the kernel keeps its emitted body.
#[test]
fn the_fused_row_body_without_the_split_is_refused_by_name() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let function = row_loss_function(&mut interner, &mut types);
    let (program, emissions) = build(&types, &interner, vec![function], false);
    assert_eq!(program.kernels.len(), 2);
    assert!(matches!(
        program.kernels[0].plan,
        CollectionKernelPlan::RowSoftmax(_)
    ));
    assert!(matches!(
        program.kernels[1].plan,
        CollectionKernelPlan::AxisReduction(_)
    ));
    assert_eq!(
        row_operands(&emissions[0], &program.kernels[0].plan),
        Err(LowerError::NotYet {
            recipe: "a row operation inside a larger kernel body"
        })
    );
    assert!(!owns_row_kernel(&emissions[0], &program.kernels[0].plan));
}

/// A top-of-kernel `assert` the host prelaunch companion owns does not make
/// the row body fused: the guard and the temporary computing its condition are
/// skipped, the row recipe still takes the body, and the KIR program prints as
/// Metal. Without that companion the same body stays refused by name.
#[test]
fn a_prelaunch_assert_prefix_does_not_disqualify_a_row_kernel() {
    use radix_mir::{MirRuntimeCall, MirStatement, MirStatementKind};

    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let r2 = rank2_tensor_ty(&mut types, [4, 4]);
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let function = device_function(
        1,
        &mut interner,
        "row_with_assert",
        &[(0, "x", r2), (1, "probabilities", r2)],
        &[0],
        vec![collection_statement(
            MirCollectionOp::TensorSoftmax,
            &[0],
            1,
            r2,
        )],
        Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
        Vec::new(),
        r2,
        true,
    );
    let (program, mut emissions) = build(&types, &interner, vec![function], false);
    assert_eq!(program.kernels.len(), 1);
    let unit = &program.kernels[0];
    assert!(matches!(unit.plan, CollectionKernelPlan::RowSoftmax(_)));
    // The assert prelude a source kernel emits: a temporary condition, then the
    // top-of-kernel assert, then the row operation and its move.
    let temp = MirTempId(100);
    let mut prelude = vec![
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::temp(temp),
                value: MirValue {
                    id: MirValueId(100),
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(true))),
                    ty: bool_ty,
                    span: span(),
                },
            },
            span: span(),
        },
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Assert,
                    args: vec![MirOperand::Temp(temp)],
                    return_ty: void_ty,
                },
            },
            span: span(),
        },
    ];
    prelude.append(&mut emissions[0].function.blocks[0].statements);
    emissions[0].function.blocks[0].statements = prelude;
    emissions[0].function.temps.push(MirTemp {
        id: temp,
        ty: bool_ty,
        span: span(),
    });
    let prelaunch = device_function(
        2,
        &mut interner,
        "row_with_assert_prelaunch",
        &[],
        &[],
        vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Assert,
                    args: vec![MirOperand::Constant(MirConstant::Bool(true))],
                    return_ty: void_ty,
                },
            },
            span: span(),
        }],
        None,
        Vec::new(),
        void_ty,
        false,
    );
    assert_eq!(
        row_operands(&emissions[0], &unit.plan),
        Err(LowerError::NotYet {
            recipe: "a row operation inside a larger kernel body".into()
        }),
        "without the host companion the assert keeps the body fused"
    );
    let mut different = prelaunch.clone();
    if let MirStatementKind::RuntimeCall { call, .. } = &mut different.blocks[0].statements[0].kind
    {
        call.args[0] = MirOperand::Constant(MirConstant::Bool(false));
    }
    assert!(matches!(
        row_operands_with_prelaunch(&emissions[0], &unit.plan, Some(&different)),
        Err(LowerError::NotYet { .. })
    ));

    // The form the lowering emits for a literal source guard (`assert true`):
    // the assert of the bare constant, with no temporary. The same law admits
    // it, and a companion asserting the other constant still does not.
    let mut literal_guard = emissions[0].clone();
    let guard_span = literal_guard.function.blocks[0].statements[0].span;
    literal_guard.function.blocks[0].statements.splice(
        0..2,
        [MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Assert,
                    args: vec![MirOperand::Constant(MirConstant::Bool(true))],
                    return_ty: void_ty,
                },
            },
            span: guard_span,
        }],
    );
    assert!(row_operands_with_prelaunch(&literal_guard, &unit.plan, Some(&prelaunch)).is_ok());
    assert!(matches!(
        row_operands_with_prelaunch(&literal_guard, &unit.plan, Some(&different)),
        Err(LowerError::NotYet { .. })
    ));

    // An unrelated temporary before the guard must not disappear from the row body.
    let mut fused_emission = emissions[0].clone();
    let extra = fused_emission.function.blocks[0].statements[0].clone();
    fused_emission.function.blocks[0]
        .statements
        .insert(0, extra);
    assert!(matches!(
        row_operands_with_prelaunch(&fused_emission, &unit.plan, Some(&prelaunch)),
        Err(LowerError::NotYet { .. })
    ));

    // Tuple construction is otherwise accepted by the row-body scan, but a
    // reference to the elided value cannot be silently dropped with the guard.
    let mut uses_guard = emissions[0].clone();
    let (mut tuple, _) = tuple_construct(&[], r2);
    if let MirStatementKind::Construct { aggregate, .. } = &mut tuple.kind {
        aggregate.fields =
            MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(MirOperand::Temp(temp))]);
    }
    uses_guard.function.blocks[0].statements.push(tuple);
    assert!(matches!(
        row_operands_with_prelaunch(&uses_guard, &unit.plan, Some(&prelaunch)),
        Err(LowerError::NotYet { .. })
    ));

    let mut conditional = prelaunch.clone();
    conditional.blocks[0].terminator.kind = radix_mir::MirTerminatorKind::Unreachable;
    assert!(matches!(
        row_operands_with_prelaunch(&emissions[0], &unit.plan, Some(&conditional)),
        Err(LowerError::NotYet { .. })
    ));
    // Each host check must cover the corresponding device guard in order.
    let mut two_guards = emissions[0].clone();
    let mut second_guard = two_guards.function.blocks[0].statements[..2].to_vec();
    if let MirStatementKind::Assign { place, value } = &mut second_guard[0].kind {
        *place = MirPlace::temp(MirTempId(101));
        value.id = MirValueId(101);
        value.kind = MirValueKind::Operand(MirOperand::Constant(MirConstant::Bool(false)));
    }
    if let MirStatementKind::RuntimeCall { call, .. } = &mut second_guard[1].kind {
        call.args[0] = MirOperand::Temp(MirTempId(101));
    }
    two_guards.function.blocks[0]
        .statements
        .splice(2..2, second_guard);
    two_guards.function.temps.push(MirTemp {
        id: MirTempId(101),
        ty: bool_ty,
        span: span(),
    });
    let mut two_checks = prelaunch.clone();
    two_checks.blocks[0]
        .statements
        .push(different.blocks[0].statements[0].clone());
    assert!(row_operands_with_prelaunch(&two_guards, &unit.plan, Some(&two_checks)).is_ok());
    let mut second_escapes = two_guards.clone();
    let (mut tuple, _) = tuple_construct(&[], r2);
    if let MirStatementKind::Construct { aggregate, .. } = &mut tuple.kind {
        aggregate.fields = MirAggregateFields::Ordered(vec![MirAggregateItem::Operand(
            MirOperand::Temp(MirTempId(101)),
        )]);
    }
    second_escapes.function.blocks[0].statements.push(tuple);
    assert!(matches!(
        row_operands_with_prelaunch(&second_escapes, &unit.plan, Some(&two_checks)),
        Err(LowerError::NotYet { .. })
    ));
    two_checks.blocks[0].statements.swap(0, 1);
    assert!(matches!(
        row_operands_with_prelaunch(&two_guards, &unit.plan, Some(&two_checks)),
        Err(LowerError::NotYet { .. })
    ));
    // A single matching host check cannot cover both guards.
    assert!(matches!(
        row_operands_with_prelaunch(&two_guards, &unit.plan, Some(&prelaunch)),
        Err(LowerError::NotYet { .. })
    ));

    let operands = row_operands_with_prelaunch(&emissions[0], &unit.plan, Some(&prelaunch))
        .expect("the prelaunch assert prefix does not disqualify the row kernel");
    let elems = BTreeMap::from([
        (operands.input, ScalarType::F32),
        (operands.output, ScalarType::F32),
    ]);
    let target = Target::metal();
    let programs = lower_row_kernel(
        &unit.entry,
        &unit.plan,
        &operands,
        &elems,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("the guarded row kernel lowers");
    assert!(!programs.is_empty());
    for program in &programs {
        validate(program, &target).unwrap_or_else(|error| panic!("{error:?}"));
    }
}

/// A standalone row function is one row kernel whether or not recipes split, and its lowered
/// program runs in the oracle to the closed form.
#[test]
fn a_standalone_row_function_lowers_whether_or_not_recipes_split() {
    for split in [false, true] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let r2 = rank2_tensor_ty(&mut types, [4, 4]);
        let function = device_function(
            1,
            &mut interner,
            "row",
            &[(0, "x", r2), (1, "probabilities", r2)],
            &[0],
            vec![collection_statement(
                MirCollectionOp::TensorSoftmax,
                &[0],
                1,
                r2,
            )],
            Some(MirOperand::Place(MirPlace::local(MirLocalId(1)))),
            Vec::new(),
            r2,
            true,
        );
        let (program, emissions) = build(&types, &interner, vec![function], split);
        assert_eq!(program.kernels.len(), 1, "split = {split}");
        assert_eq!(emissions.len(), 1);
        let unit = &program.kernels[0];
        let CollectionKernelPlan::RowSoftmax(plan) = &unit.plan else {
            panic!("split = {split}: a standalone softmax keeps the row plan")
        };
        assert!(matches!(
            plan.dims,
            RowOpDims::Literal { rows: 4, width: 4 }
        ));
        let (operands, programs) = lowered_row_programs(unit, &emissions[0]);
        assert!(operands.gamma.is_none() && operands.epsilon.is_none());
        assert!(!programs.is_empty());
        let x = data(9, 16);
        let reference = softmax_reference(&x, 4);
        for program in &programs {
            assert!(extents(program).is_empty(), "split = {split}");
            let got = run_rows(program, &operands, 4, 4, &x);
            close(
                &got,
                &reference,
                &format!("split = {split}: the standalone softmax runs to the closed form"),
            );
        }
    }
}

/// The cross-entropy backward companion over `dims` logits and one-hot targets, the
/// constructor fixture's operations and generated-function identity: the dead primal loss,
/// the softmax, the elementwise `upstream × (softmax − targets) / batch` tail, and the tuple
/// of both gradients. `source` marks the function generated, which the decomposition needs to
/// drop the dead loss.
fn cross_entropy_companion(
    interner: &mut Interner,
    types: &mut TypeTable,
    dims: [u64; 2],
) -> MirFunction {
    let tensor = rank2_tensor_ty(types, dims);
    let scalar = f32(types);
    let tuple = MirType::semantic(types.tuple(vec![tensor.semantic_id(), tensor.semantic_id()]));
    let (construct, temp) = tuple_construct(&[8, 9], tuple);
    let mut function = device_function(
        1,
        interner,
        "loss_backward",
        &[
            (0, "logits", tensor),
            (1, "targets", tensor),
            (2, "upstream", scalar),
            (3, "batch", scalar),
            (4, "probabilities", tensor),
            (5, "diff", tensor),
            (6, "divided", tensor),
            (7, "seed", tensor),
            (8, "gradient", tensor),
            (9, "other", tensor),
            (10, "zero", scalar),
            (11, "loss", scalar),
        ],
        &[0, 1, 2],
        vec![
            collection_statement(MirCollectionOp::TensorCruxEntropia, &[0, 1], 11, scalar),
            scalar_assign(3, dims[0] as f64, scalar),
            scalar_assign(10, 0.0, scalar),
            collection_statement(MirCollectionOp::TensorSoftmax, &[0], 4, tensor),
            collection_statement(MirCollectionOp::TensorSub, &[4, 1], 5, tensor),
            collection_statement(MirCollectionOp::TensorDiv, &[5, 3], 6, tensor),
            collection_statement(MirCollectionOp::TensorFill, &[0, 2], 7, tensor),
            collection_statement(MirCollectionOp::TensorMul, &[7, 6], 8, tensor),
            collection_statement(MirCollectionOp::TensorFill, &[1, 10], 9, tensor),
            construct,
        ],
        Some(MirOperand::Temp(temp)),
        vec![MirTemp {
            id: temp,
            ty: tuple,
            span: span(),
        }],
        tuple,
        true,
    );
    function.source = Some(radix_hir::DefId(0x8000_0001));
    function
}

/// The buffer id the unit's resource at `binding` carries: the device program's shared buffer
/// identity, which both stages' bindings resolve through.
fn bound_buffer(unit: &KernelUnit, binding: u32) -> BufferId {
    unit.resources
        .iter()
        .find(|resource| resource.binding.binding == binding)
        .unwrap_or_else(|| panic!("binding {binding} is materialized"))
        .buffer
        .id
}

/// The binding a stage's parameter name carries.
fn named_binding(name: &str) -> u32 {
    name.strip_prefix('b')
        .and_then(|digits| digits.parse().ok())
        .unwrap_or_else(|| panic!("{name} is not a binding-named parameter"))
}

/// Bind `program`'s stage parameters into `memory` from the device program's buffers: every
/// buffer name resolves through `unit`'s resources to its buffer id, and a scalar parameter
/// takes its value from the one-element buffer its binding carries. One memory serves both
/// stages, its names rebound per stage as a launch rebinds its resources.
fn bind_stage(
    unit: &KernelUnit,
    program: &Program,
    device: &BTreeMap<BufferId, Buffer>,
    mut memory: Memory,
) -> Memory {
    let params: Vec<&Param> = program
        .stages
        .iter()
        .flat_map(|stage| stage.params())
        .collect();
    for param in params {
        match param {
            Param::Buffer { name, .. } => {
                let buffer = device
                    .get(&bound_buffer(unit, named_binding(name)))
                    .unwrap_or_else(|| panic!("no device buffer for {name}"));
                memory = memory.with_buffer(name, buffer.clone());
            }
            Param::Scalar { name, .. } => {
                let buffer = device
                    .get(&bound_buffer(unit, named_binding(name)))
                    .unwrap_or_else(|| panic!("no device buffer for scalar {name}"));
                let [value] = buffer.f32s()[..] else {
                    panic!("scalar {name} binds one element");
                };
                memory = memory.with_scalar(name, Value::F32(value));
            }
            // A `Range` or `SlabOrigin` left unbound is the whole window and a global
            // replica, the binding of an unsplit launch.
            _ => {}
        }
    }
    memory
}

/// Return the buffers a stage wrote to the device program's table, by binding.
fn write_back(
    unit: &KernelUnit,
    program: &Program,
    memory: &Memory,
    device: &mut BTreeMap<BufferId, Buffer>,
) {
    let params: Vec<&Param> = program
        .stages
        .iter()
        .flat_map(|stage| stage.params())
        .collect();
    for param in params {
        if let Param::Buffer { name, access, .. } = param
            && *access != Access::Read
        {
            let buffer = memory
                .buffer(name)
                .cloned()
                .unwrap_or_else(|| panic!("the stage wrote {name}"));
            device.insert(bound_buffer(unit, named_binding(name)), buffer);
        }
    }
}

/// The generated cross-entropy companion executes its split stages in the KIR oracle: the row
/// stage writes the shared buffer the device program binds to its output, the elementwise tail
/// reads that same buffer back as its input, and both tuple outputs hold the closed form
/// `upstream × (softmax − targets) / batch` and zeros under a non-unit upstream. A dropped or
/// wrong scalar, or a tail reading any buffer but the row's output, moves the values off the
/// closed form.
#[test]
fn split_cross_entropy_companion_executes() {
    let width = 4usize;
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let function = cross_entropy_companion(&mut interner, &mut types, [2, 4]);
    let (program, emissions) = build(&types, &interner, vec![function], true);
    assert_eq!(program.kernels.len(), 2);
    let (row_unit, tail_unit) = (&program.kernels[0], &program.kernels[1]);
    assert!(matches!(row_unit.plan, CollectionKernelPlan::RowSoftmax(_)));
    assert!(matches!(tail_unit.plan, CollectionKernelPlan::Elementwise));

    let (row_operands, row_programs) = lowered_row_programs(row_unit, &emissions[0]);
    let validation = MirValidationContext::new(&types);
    let restored = emissions[1]
        .types
        .clone()
        .map(radix_types::TypeTable::from_snapshot)
        .transpose()
        .expect("the tail's subchain type table restores");
    let scoped = restored.as_ref().map(|types| validation.with_types(types));
    let context = scoped.as_ref().unwrap_or(&validation);
    let tail_program = lower_tensor_kernel(
        &LaneKernel {
            name: &tail_unit.entry,
            function: &emissions[1].function,
            signature: &emissions[1].signature,
            context,
            domain: Some(0),
            rank: 0,
            nested_workgroup: None,
            functions: &[],
            recoverable: &[],
            checked_slots: &[],
        },
        &tail_unit.plan,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect("the tail kernel lowers to KIR");
    validate(&tail_program, &Target::cranelift()).unwrap_or_else(|error| panic!("{error:?}"));
    assert!(
        extents(&tail_program).is_empty(),
        "the [2,4] shape stays literal in the tail"
    );

    // The device program's buffer wiring: the row's output is the tail's input, and the two
    // tuple outputs are distinct buffers.
    let shared = bound_buffer(row_unit, row_operands.output);
    assert_eq!(
        shared,
        bound_buffer(tail_unit, emissions[1].signature.input.binding),
        "the row output is the tail input"
    );
    let gradient = bound_buffer(tail_unit, emissions[1].signature.output.binding);
    let other = bound_buffer(tail_unit, emissions[1].signature.extra_outputs[0].binding);
    assert_ne!(
        gradient, other,
        "the two tuple outputs are distinct buffers"
    );

    // Distinct logits, one-hot targets, a non-unit upstream and the in-body batch of two.
    let logits = data(11, 2 * width);
    let one_hot = |hot: usize| {
        let mut row = vec![0.0f32; width];
        row[hot] = 1.0;
        row
    };
    let targets = [one_hot(1), one_hot(3)].concat();
    let upstream = 2.5f32;
    let batch = 2.0f64;
    let probabilities = softmax_reference(&logits, width);

    // The device program's buffers keyed by the ids its units' resources carry — the table
    // both stages' bindings resolve through.
    let mut device = BTreeMap::from([
        (
            bound_buffer(row_unit, row_operands.input),
            Buffer::from_f32(&logits),
        ),
        (shared, Buffer::zeroed(ScalarType::F32, logits.len())),
        (
            bound_buffer(tail_unit, emissions[1].signature.extra_inputs[0].binding),
            Buffer::from_f32(&targets),
        ),
        (
            bound_buffer(tail_unit, emissions[1].signature.extra_inputs[1].binding),
            Buffer::from_f32(&[upstream]),
        ),
        (gradient, Buffer::zeroed(ScalarType::F32, logits.len())),
        // A nonzero sentinel makes missing or partial writes to the zero gradient visible.
        (other, Buffer::from_f32(&vec![7.0; logits.len()])),
    ]);

    // One oracle memory over the device program's buffers, shared by both stages: each
    // stage's KIR names are bound through its unit's resources, and what a stage writes
    // returns to the table the next stage binds from.
    let mut memory = Memory::new();
    for row_program in &row_programs {
        memory = bind_stage(row_unit, row_program, &device, memory);
        let execution = run(row_program, &mut memory).expect("the row stage runs");
        assert_eq!(execution.fault, None);
        write_back(row_unit, row_program, &memory, &mut device);
    }
    close(
        &device[&shared].f32s(),
        &probabilities,
        "the row stage writes the softmax the tail reads",
    );

    // The tail stage over the same memory, its names rebound from the device buffers.
    memory = bind_stage(tail_unit, &tail_program, &device, memory);
    let execution = run(&tail_program, &mut memory).expect("the tail stage runs");
    assert_eq!(execution.fault, None);
    write_back(tail_unit, &tail_program, &memory, &mut device);

    let want: Vec<f64> = probabilities
        .iter()
        .zip(&targets)
        .map(|(p, t)| f64::from(upstream) * (p - f64::from(*t)) / batch)
        .collect();
    close(
        &device[&gradient].f32s(),
        &want,
        "the logit gradient is upstream × (softmax − targets) / batch",
    );
    assert!(
        device[&other].f32s().iter().all(|value| *value == 0.0),
        "the target gradient is zero: {:?}",
        device[&other].f32s()
    );
}

/// The generated cross-entropy companion over row counts other than two: the fixture's in-body
/// batch scalar is the shape's row count, so the tail's closed form `upstream × (softmax −
/// targets) / batch` divides by the actual rows. A divisor pinned at two moves the three- and
/// four-row gradients off the form.
#[test]
fn split_cross_entropy_companion_divides_by_the_row_count() {
    for (rows, width) in [(3usize, 5usize), (4, 8)] {
        let mut types = TypeTable::new();
        let mut interner = Interner::new();
        let function =
            cross_entropy_companion(&mut interner, &mut types, [rows as u64, width as u64]);
        let (program, emissions) = build(&types, &interner, vec![function], true);
        assert_eq!(program.kernels.len(), 2);
        let (row_unit, tail_unit) = (&program.kernels[0], &program.kernels[1]);

        let (row_operands, row_programs) = lowered_row_programs(row_unit, &emissions[0]);
        let validation = MirValidationContext::new(&types);
        let restored = emissions[1]
            .types
            .clone()
            .map(radix_types::TypeTable::from_snapshot)
            .transpose()
            .expect("the tail's subchain type table restores");
        let scoped = restored.as_ref().map(|types| validation.with_types(types));
        let context = scoped.as_ref().unwrap_or(&validation);
        let tail_program = lower_tensor_kernel(
            &LaneKernel {
                name: &tail_unit.entry,
                function: &emissions[1].function,
                signature: &emissions[1].signature,
                context,
                domain: Some(0),
                rank: 0,
                nested_workgroup: None,
                functions: &[],
                recoverable: &[],
                checked_slots: &[],
            },
            &tail_unit.plan,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::Bounded,
        )
        .expect("the tail kernel lowers to KIR");
        validate(&tail_program, &Target::cranelift()).unwrap_or_else(|error| panic!("{error:?}"));

        let shared = bound_buffer(row_unit, row_operands.output);
        assert_eq!(
            shared,
            bound_buffer(tail_unit, emissions[1].signature.input.binding),
            "{rows}x{width}: the row output is the tail input"
        );
        let gradient = bound_buffer(tail_unit, emissions[1].signature.output.binding);
        let other = bound_buffer(tail_unit, emissions[1].signature.extra_outputs[0].binding);

        let logits = data(11, rows * width);
        let targets: Vec<f32> = (0..rows * width)
            .map(|i| {
                if i % width == (2 * (i / width) + 1) % width {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let upstream = 2.5f32;
        let batch = rows as f64;
        let probabilities = softmax_reference(&logits, width);

        let mut device = BTreeMap::from([
            (
                bound_buffer(row_unit, row_operands.input),
                Buffer::from_f32(&logits),
            ),
            (shared, Buffer::zeroed(ScalarType::F32, logits.len())),
            (
                bound_buffer(tail_unit, emissions[1].signature.extra_inputs[0].binding),
                Buffer::from_f32(&targets),
            ),
            (
                bound_buffer(tail_unit, emissions[1].signature.extra_inputs[1].binding),
                Buffer::from_f32(&[upstream]),
            ),
            (gradient, Buffer::zeroed(ScalarType::F32, logits.len())),
            (other, Buffer::from_f32(&vec![7.0; logits.len()])),
        ]);

        let mut memory = Memory::new();
        for row_program in &row_programs {
            memory = bind_stage(row_unit, row_program, &device, memory);
            let execution = run(row_program, &mut memory).expect("the row stage runs");
            assert_eq!(execution.fault, None);
            write_back(row_unit, row_program, &memory, &mut device);
        }
        close(
            &device[&shared].f32s(),
            &probabilities,
            &format!("{rows}x{width}: the row stage writes the softmax the tail reads"),
        );

        memory = bind_stage(tail_unit, &tail_program, &device, memory);
        let execution = run(&tail_program, &mut memory).expect("the tail stage runs");
        assert_eq!(execution.fault, None);
        write_back(tail_unit, &tail_program, &memory, &mut device);

        let want: Vec<f64> = probabilities
            .iter()
            .zip(&targets)
            .map(|(p, t)| f64::from(upstream) * (p - f64::from(*t)) / batch)
            .collect();
        close(
            &device[&gradient].f32s(),
            &want,
            &format!("{rows}x{width}: the logit gradient is upstream × (softmax − targets) / rows"),
        );
        assert!(
            device[&other].f32s().iter().all(|value| *value == 0.0),
            "{rows}x{width}: the target gradient is zero: {:?}",
            device[&other].f32s()
        );
    }
}

#[path = "common/row_split_repeated_test.rs"]
mod repeated_test;

#[path = "common/row_split_repeated_companion_test.rs"]
mod repeated_companion_test;

#[path = "common/row_split_companion_test.rs"]
mod companion_test;
