//! A whole-tensor elementwise kernel over run-time extents, lowered from
//! hand-built MIR: `o ⇇ a + b` declares each run-time axis as an extent
//! parameter and launches over the product of the result's extents, and an
//! operand whose run-time axes are neither the result's nor a strict trailing
//! suffix is refused by name.

#[allow(dead_code, reason = "the shared harness serves several test binaries")]
mod common;

use radix_kir::printer::Printer;
use radix_kir::{Determinism, KernelTier, Launch, Param, Size, Target};
use radix_kir_lower::kernel_plan::{
    AxisReductionPlan, CollectionKernelPlan, OobPaddingPolicy, ReduceOp, ReductionPlan,
    SharedMemoryLayout, TransposePlan,
};
use radix_kir_lower::lane::{LaneKernel, lower_tensor_kernel};
use radix_kir_oracle::{Buffer, Memory, run};
use radix_lexer::Span;
use radix_mir::abi::{RUNTIME_SHAPED_ELEMENT_COUNT, ReducedProjection};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCollectionOp, MirFunction, MirFunctionId, MirIntrinsic,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId,
    MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, RuntimeExtentId, TypeTable};

const A: u32 = 0;
const B: u32 = 1;
const O: u32 = 2;

fn mir(ty: radix_types::TypeId) -> MirType {
    MirType::semantic(ty)
}

/// A run-time shaped tensor whose axes are function-parameter `parameter`'s.
fn runtime_tensor(types: &mut TypeTable, parameter: u32, rank: u32) -> (MirType, Vec<MirType>) {
    runtime_tensor_axes(
        types,
        &(0..rank).map(|axis| (parameter, axis)).collect::<Vec<_>>(),
    )
}

/// A run-time shaped tensor whose axes use the listed function-parameter axes.
fn runtime_tensor_axes(
    types: &mut TypeTable,
    runtime_axes: &[(u32, u32)],
) -> (MirType, Vec<MirType>) {
    runtime_tensor_axes_width(types, runtime_axes, NumericWidth::F32)
}

fn runtime_tensor_axes_width(
    types: &mut TypeTable,
    runtime_axes: &[(u32, u32)],
    width: NumericWidth,
) -> (MirType, Vec<MirType>) {
    let primitive = if matches!(width, NumericWidth::I32 | NumericWidth::U32) {
        Primitive::Int
    } else {
        Primitive::Float
    };
    let element = types.sized_numeric(primitive, width);
    let axes: Vec<_> = runtime_axes
        .iter()
        .map(|&(parameter, axis)| {
            types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
                parameter,
                axis,
            }))
        })
        .collect();
    let shape = match axes.as_slice() {
        [only] => *only,
        _ => types.intern_index(IndexExpr::Tuple(axes)),
    };
    (
        mir(types.tensor_with_shape(element, shape)),
        vec![mir(element)],
    )
}

/// `o ⇇ a + b` at run-time extents; `right_parameter` names the symbol `b`'s
/// axes use.
fn kernel<'a>(
    _types: &'a TypeTable,
    function: &'a MirFunction,
    signature: &'a MirKernelSignature,
    context: &'a MirValidationContext<'a>,
) -> LaneKernel<'a> {
    LaneKernel {
        name: "add",
        function,
        signature,
        context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    }
}

/// Build the function and signature; `right_parameter` is the size symbol of
/// `b`'s axes.
fn build(rank: u32, right_parameter: u32) -> (TypeTable, MirFunction, MirKernelSignature) {
    let mut types = TypeTable::new();
    let (tensor, _) = runtime_tensor(&mut types, 0, rank);
    let (right, _) = runtime_tensor(&mut types, right_parameter, rank);
    build_with_types(types, tensor, right)
}

fn build_bias() -> (TypeTable, MirFunction, MirKernelSignature) {
    let mut types = TypeTable::new();
    let (tensor, _) = runtime_tensor(&mut types, 0, 2);
    let (bias, _) = runtime_tensor_axes(&mut types, &[(0, 1)]);
    build_with_types(types, tensor, bias)
}

fn build_prefix() -> (TypeTable, MirFunction, MirKernelSignature) {
    let mut types = TypeTable::new();
    let (tensor, _) = runtime_tensor(&mut types, 0, 2);
    let (prefix, _) = runtime_tensor_axes(&mut types, &[(0, 0)]);
    build_with_types(types, tensor, prefix)
}

fn build_ambiguous() -> (TypeTable, MirFunction, MirKernelSignature) {
    let mut types = TypeTable::new();
    let (tensor, _) = runtime_tensor_axes(&mut types, &[(0, 0), (0, 0)]);
    let (ambiguous, _) = runtime_tensor_axes(&mut types, &[(0, 0)]);
    build_with_types(types, tensor, ambiguous)
}

fn build_multi_axis_bias() -> (TypeTable, MirFunction, MirKernelSignature) {
    let mut types = TypeTable::new();
    let (tensor, _) = runtime_tensor(&mut types, 0, 3);
    let (bias, _) = runtime_tensor_axes(&mut types, &[(0, 1), (0, 2)]);
    build_with_types(types, tensor, bias)
}

fn build_with_types(
    mut types: TypeTable,
    tensor: MirType,
    right: MirType,
) -> (TypeTable, MirFunction, MirKernelSignature) {
    let extent = mir(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let unit = mir(types.primitive(Primitive::Void));
    let local = |id: u32, ty: MirType, mutable: bool| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span: Span::default(),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(A),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(B),
                name: None,
                ty: right,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(O),
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: vec![
            local(A, tensor, false),
            local(B, right, false),
            local(O, tensor, true),
        ],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(O)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Add,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(A))),
                            rhs: MirOperand::Place(MirPlace::local(MirLocalId(B))),
                        },
                        ty: tensor,
                        span: Span::default(),
                    },
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: unit,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, role, access, local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: local_type(&function, local),
        element_count: radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let extent_resource = |binding, axis| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::TensorAxisExtent {
            tensor_binding: 0,
            axis,
        },
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty: extent,
        element_count: 1,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            A,
        ),
        extra_inputs: vec![
            resource(
                1,
                MirKernelResourceRole::Input,
                MirKernelResourceAccess::Read,
                B,
            ),
            extent_resource(3, 0),
        ],
        output: resource(
            2,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            O,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    (types, function, signature)
}

fn local_type(function: &MirFunction, local: u32) -> MirType {
    function
        .params
        .iter()
        .find(|param| param.local.0 == local)
        .map_or(function.return_ty, |param| param.ty)
}

#[test]
fn literal_elementwise_loads_require_a_proven_buffer_base_alignment() {
    for count in [4_u64, 5, 8, 9, 10, 11, 256] {
        let mut types = TypeTable::new();
        let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let shape = types.intern_index(IndexExpr::Literal(count));
        let tensor = mir(types.tensor_with_shape(element, shape));
        let (types, function, mut signature) = build_with_types(types, tensor, tensor);
        signature.input.element_count = count;
        signature.extra_inputs[0].element_count = count;
        signature.extra_inputs.truncate(1);
        signature.output.element_count = count;
        let context = MirValidationContext::new(&types);
        let kernel = kernel(&types, &function, &signature, &context);
        for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
            let program = lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &target,
                KernelTier::Default,
                Determinism::default(),
            )
            .expect("literal add lowers");
            radix_kir::validate(&program, &target).expect("literal add validates");
            let stage = &program.stages[0];
            for param in stage.params() {
                if let Param::Buffer { align, .. } = param {
                    assert_eq!(*align, radix_kir::param::AlignFact::Element);
                }
            }
            let body = format!("{:?}", stage.kernel().expect("kernel").body);
            if count.is_multiple_of(4) {
                assert_eq!(
                    body.matches("width: W4").count(),
                    2,
                    "two proven input loads: {body}"
                );
                assert_eq!(
                    body.matches("Bytes(16)").count(),
                    2,
                    "both loads prove alignment: {body}"
                );
            } else {
                assert!(!body.contains("width: W4"), "scalar tail: {body}");
            }
            assert!(
                !body.contains("width: W4, policy:"),
                "computed stores stay scalar: {body}"
            );
            if target == Target::cranelift() {
                radix_kir_clif::kir::ClifPrinter
                    .print(&program, &target)
                    .unwrap();
            } else if target == Target::metal() {
                radix_kir::validate(&program, &target).unwrap();
            }
            let input: Vec<_> = (0..count).map(|i| i as f32).collect();
            let expected: Vec<_> = input.iter().map(|x| x + x).collect();
            let mut memory = Memory::new()
                .with_buffer(
                    "b0",
                    Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
                )
                .with_buffer(
                    "b1",
                    Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
                )
                .with_buffer(
                    "b2",
                    Buffer::zeroed(radix_kir::ScalarType::F32, count as usize),
                );
            let execution = run(&program, &mut memory).expect("oracle runs");
            assert!(execution.fault.is_none(), "{:?}", execution.fault);
            assert_eq!(memory.buffer("b2").unwrap().bytes(), bytes(&expected));
        }
    }
}

#[test]
fn literal_elementwise_copy_executes_wide_store() {
    for count in [8_u64, 256] {
        let mut types = TypeTable::new();
        let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let shape = types.intern_index(IndexExpr::Literal(count));
        let tensor = mir(types.tensor_with_shape(element, shape));
        let (types, mut function, mut signature) = build_with_types(types, tensor, tensor);
        let MirStatementKind::Assign { value, .. } = &mut function.blocks[0].statements[0].kind
        else {
            panic!("assignment")
        };
        value.kind = MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(A))));
        signature.input.element_count = count;
        signature.extra_inputs[0].element_count = count;
        signature.extra_inputs.truncate(1);
        signature.output.element_count = count;
        let context = MirValidationContext::new(&types);
        let kernel = kernel(&types, &function, &signature, &context);
        for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
            let program = lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &target,
                KernelTier::Default,
                Determinism::default(),
            )
            .unwrap();
            radix_kir::validate(&program, &target).unwrap();
            if target == Target::cranelift() {
                radix_kir_clif::kir::ClifPrinter
                    .print(&program, &target)
                    .unwrap();
            } else if target == Target::metal() {
                radix_kir::validate(&program, &target).unwrap();
            }
            if count == 256 {
                let width = radix_kir_lower::lane::lane_workgroup_for_target(&target);
                assert_eq!(
                    program.stages[0].launch,
                    Launch::linear(Size::lit(width), Size::lit(1))
                );
            }
            let body = format!("{:?}", program.stages[0].kernel().unwrap().body);
            assert!(
                body.contains("width: W4, policy: Plain"),
                "wide copy store: {body}"
            );
            let input: Vec<_> = (0..count)
                .map(|i| match i % 4 {
                    0 => f32::from_bits(0x8000_0000),
                    1 => f32::from_bits(0x7fc0_0123),
                    _ => (i as f32) - 71.0,
                })
                .collect();
            let mut memory = Memory::new()
                .with_buffer(
                    "b0",
                    Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
                )
                .with_buffer(
                    "b1",
                    Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
                )
                .with_buffer(
                    "b2",
                    Buffer::zeroed(radix_kir::ScalarType::F32, count as usize),
                );
            let result = run(&program, &mut memory).unwrap();
            assert!(result.fault.is_none(), "{:?}", result.fault);
            assert_eq!(memory.buffer("b2").unwrap().bytes(), bytes(&input));
        }
    }
}

#[test]
fn elementwise_in_place_read_remains_scalar() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = mir(types.tensor_with_shape(element, shape));
    let (types, mut function, mut signature) = build_with_types(types, tensor, tensor);
    let MirStatementKind::Assign { value, .. } = &mut function.blocks[0].statements[0].kind else {
        panic!("assignment")
    };
    value.kind = MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(O))));
    signature.input.element_count = 8;
    signature.extra_inputs[0].element_count = 8;
    signature.extra_inputs.truncate(1);
    signature.output.element_count = 8;
    signature.output.access = MirKernelResourceAccess::ReadWrite;
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let program = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &target,
            KernelTier::Default,
            Determinism::default(),
        )
        .unwrap();
        radix_kir::validate(&program, &target).unwrap();
        let body = format!("{:?}", program.stages[0].kernel().unwrap().body);
        assert!(
            !body.contains("width: W4"),
            "read/write buffer must stay scalar: {body}"
        );
        let input = [1., 2., 3., 4., 5., 6., 7., 8.];
        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
            )
            .with_buffer(
                "b1",
                Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
            )
            .with_buffer(
                "b2",
                Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
            );
        let result = run(&program, &mut memory).unwrap();
        assert!(result.fault.is_none(), "{:?}", result.fault);
        assert_eq!(memory.buffer("b2").unwrap().bytes(), bytes(&input));
    }
}

#[test]
fn elementwise_copy_keeps_scalar_stores_across_other_computation() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = mir(types.tensor_with_shape(element, shape));
    let (types, mut function, mut signature) = build_with_types(types, tensor, tensor);
    let mut copy = function.blocks[0].statements[0].clone();
    let MirStatementKind::Assign { value, .. } = &mut copy.kind else {
        panic!("assignment")
    };
    value.id = MirValueId(1);
    value.kind = MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(A))));
    function.blocks[0].statements.push(copy);
    signature.input.element_count = 8;
    signature.extra_inputs[0].element_count = 8;
    signature.extra_inputs.truncate(1);
    signature.output.element_count = 8;
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let target = Target::cranelift();
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &target,
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    let body = format!("{:?}", program.stages[0].kernel().unwrap().body);
    assert!(
        !body.contains("width: W4, policy:"),
        "must not move stores over other computations: {body}"
    );
    let input = [1., 2., 3., 4., 5., 6., 7., 8.];
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
        )
        .with_buffer(
            "b1",
            Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
        )
        .with_buffer("b2", Buffer::zeroed(radix_kir::ScalarType::F32, 8));
    let result = run(&program, &mut memory).unwrap();
    assert!(result.fault.is_none(), "{:?}", result.fault);
    assert_eq!(memory.buffer("b2").unwrap().bytes(), bytes(&input));
}

#[test]
fn literal_i32_wide_load_preserves_carrier_and_overflow_traps() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = mir(types.tensor_with_shape(element, shape));
    let (types, function, mut signature) = build_with_types(types, tensor, tensor);
    signature.input.element_count = 8;
    signature.extra_inputs[0].element_count = 8;
    signature.extra_inputs.truncate(1);
    signature.output.element_count = 8;
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let ibytes = |values: &[i32]| {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let program = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &target,
            KernelTier::Default,
            Determinism::default(),
        )
        .unwrap();
        radix_kir::validate(&program, &target).unwrap();
        if target == Target::cranelift() {
            radix_kir_clif::kir::ClifPrinter
                .print(&program, &target)
                .unwrap();
        } else {
            radix_kir::validate(&program, &target).unwrap();
        }
        let body = format!("{:?}", program.stages[0].kernel().unwrap().body);
        assert!(
            body.contains("width: W4") && body.contains("Bytes(16)"),
            "{body}"
        );
        assert!(
            !body.contains("width: W4, policy:"),
            "i32 stores stay scalar: {body}"
        );
        let left = [i32::MAX - 1, i32::MIN + 1, -100, -1, 0, 1, 20, 123];
        let right = [1, -1, 99, 1, 0, -1, 22, 4];
        let expected = [i32::MAX, i32::MIN, -1, 0, 0, 0, 42, 127];
        let memory = || {
            Memory::new()
                .with_buffer(
                    "b0",
                    Buffer::from_bytes(radix_kir::ScalarType::I32, ibytes(&left)),
                )
                .with_buffer(
                    "b1",
                    Buffer::from_bytes(radix_kir::ScalarType::I32, ibytes(&right)),
                )
                .with_buffer("b2", Buffer::zeroed(radix_kir::ScalarType::I32, 8))
        };
        let mut valid = memory();
        let execution = run(&program, &mut valid).unwrap();
        assert!(execution.fault.is_none(), "{:?}", execution.fault);
        assert_eq!(valid.buffer("b2").unwrap().bytes(), ibytes(&expected));
        let mut invalid = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(radix_kir::ScalarType::I32, ibytes(&[i32::MAX; 8])),
            )
            .with_buffer(
                "b1",
                Buffer::from_bytes(radix_kir::ScalarType::I32, ibytes(&[1; 8])),
            )
            .with_buffer("b2", Buffer::zeroed(radix_kir::ScalarType::I32, 8));
        let fault = run(&program, &mut invalid)
            .unwrap()
            .fault
            .expect("overflow must trap");
        assert!(
            matches!(
                fault.kind,
                radix_kir_oracle::FaultKind::Trap(
                    radix_kir::semantics::NumericError::OutOfRange { .. }
                )
            ),
            "{fault:?}"
        );
    }
}

#[test]
fn literal_elementwise_broadcast_and_constant_index_remain_scalar() {
    for indexed in [false, true] {
        let mut types = TypeTable::new();
        let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let shape = types.intern_index(IndexExpr::Literal(8));
        let narrow_shape = types.intern_index(IndexExpr::Literal(if indexed { 8 } else { 1 }));
        let tensor = mir(types.tensor_with_shape(element, shape));
        let narrow = mir(types.tensor_with_shape(element, narrow_shape));
        let (types, mut function, mut signature) = build_with_types(types, tensor, narrow);
        if indexed {
            let MirStatementKind::Assign { value, .. } = &mut function.blocks[0].statements[0].kind
            else {
                panic!("assignment")
            };
            let MirValueKind::Binary { rhs, .. } = &mut value.kind else {
                panic!("binary")
            };
            let mut place = MirPlace::local(MirLocalId(B));
            place
                .projections
                .push(radix_mir::MirProjection::Index(MirOperand::Constant(
                    radix_mir::MirConstant::Int(0),
                )));
            *rhs = MirOperand::Place(place);
        }
        signature.input.element_count = 8;
        signature.extra_inputs[0].element_count = if indexed { 8 } else { 1 };
        signature.extra_inputs.truncate(1);
        signature.output.element_count = 8;
        let context = MirValidationContext::new(&types);
        let kernel = kernel(&types, &function, &signature, &context);
        for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
            let program = lower_tensor_kernel(
                &kernel,
                &CollectionKernelPlan::Elementwise,
                &target,
                KernelTier::Default,
                Determinism::default(),
            )
            .unwrap();
            radix_kir::validate(&program, &target).unwrap();
            let body = format!("{:?}", program.stages[0].kernel().unwrap().body);
            assert_eq!(
                body.matches("width: W4").count(),
                1,
                "only the same-shape input is wide: {body}"
            );
            let input: Vec<_> = (0..8).map(|i| i as f32).collect();
            let bias = if indexed { vec![10.0; 8] } else { vec![10.0] };
            let expected: Vec<_> = input.iter().map(|x| x + 10.0).collect();
            let mut memory = Memory::new()
                .with_buffer(
                    "b0",
                    Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
                )
                .with_buffer(
                    "b1",
                    Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&bias)),
                )
                .with_buffer("b2", Buffer::zeroed(radix_kir::ScalarType::F32, 8));
            let result = run(&program, &mut memory).unwrap();
            assert!(result.fault.is_none(), "{:?}", result.fault);
            assert_eq!(memory.buffer("b2").unwrap().bytes(), bytes(&expected));
        }
    }
}

#[test]
fn elementwise_copy_does_not_reorder_a_constant_index_output_read() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor = mir(types.tensor_with_shape(element, shape));
    let (types, mut function, mut signature) = build_with_types(types, tensor, tensor);
    let d = MirLocalId(3);
    let mut param = function.params[2].clone();
    param.local = d;
    function.params.push(param);
    let mut local = function.locals[2].clone();
    local.id = d;
    function.locals.push(local);
    let mut read = MirPlace::local(MirLocalId(O));
    read.projections
        .push(radix_mir::MirProjection::Index(MirOperand::Constant(
            radix_mir::MirConstant::Int(1),
        )));
    let mut before = function.blocks[0].statements[0].clone();
    let MirStatementKind::Assign { place, value } = &mut before.kind else {
        panic!("assignment")
    };
    *place = MirPlace::local(d);
    let MirValueKind::Binary { rhs, .. } = &mut value.kind else {
        panic!("binary")
    };
    *rhs = MirOperand::Place(read);
    let MirStatementKind::Assign { value, .. } = &mut function.blocks[0].statements[0].kind else {
        panic!("assignment")
    };
    value.kind = MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(A))));
    value.id = MirValueId(1);
    function.blocks[0].statements.insert(0, before);
    signature.input.element_count = 4;
    signature.extra_inputs[0].element_count = 4;
    signature.extra_inputs.truncate(1);
    signature.output.element_count = 4;
    signature.output.access = MirKernelResourceAccess::ReadWrite;
    let mut second_output = signature.output.clone();
    second_output.binding = 3;
    second_output.access = MirKernelResourceAccess::Write;
    second_output.source_local = Some(d);
    signature.extra_outputs.push(second_output);
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let target = Target::cranelift();
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &target,
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    let body = format!("{:?}", program.stages[0].kernel().unwrap().body);
    assert!(
        !body.contains("width: W4, policy:"),
        "read/write output must not be coalesced: {body}"
    );
    let input = [1., 2., 3., 4.];
    let old = [10., 20., 30., 40.];
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
        )
        .with_buffer(
            "b1",
            Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
        )
        .with_buffer(
            "b2",
            Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&old)),
        )
        .with_buffer("b3", Buffer::zeroed(radix_kir::ScalarType::F32, 4));
    let result = run(&program, &mut memory).unwrap();
    assert!(result.fault.is_none(), "{:?}", result.fault);
    assert_eq!(memory.buffer("b2").unwrap().bytes(), bytes(&input));
    // Each group is evaluated lane by lane. Its first two reads precede the
    // scalar store of element 1 in the first group.
    assert_eq!(
        memory.buffer("b3").unwrap().bytes(),
        bytes(&[21., 22., 5., 6.])
    );
}

#[test]
fn a_same_shape_runtime_add_declares_extent_params_and_launches_over_them() {
    let (types, function, signature) = build(1, 0);
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"));
    let stage = &program.stages[0];
    for name in ["b0", "b1", "b2"] {
        assert!(
            stage.params().contains(&Param::extent(name, 0)),
            "every run-time axis is an extent parameter: {name}"
        );
    }
    assert_eq!(
        stage.launch,
        Launch::linear(
            Size::lit(64),
            Size::extent("b2", 0)
                .div_ceil(Size::lit(4))
                .div_ceil(Size::lit(64)),
        )
    );
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&[1.0, 2.0, 3.0])),
        )
        .with_buffer(
            "b1",
            Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&[10.0, 20.0, 30.0])),
        )
        .with_buffer("b2", Buffer::zeroed(radix_kir::ScalarType::F32, 3))
        .with_extent("b0", 0, 3)
        .with_extent("b1", 0, 3)
        .with_extent("b2", 0, 3);
    let execution = run(&program, &mut memory).expect("the oracle runs the lowered kernel");
    assert!(execution.fault.is_none(), "fault: {:?}", execution.fault);
    assert_eq!(
        memory.buffer("b2").expect("the output buffer").bytes(),
        bytes(&[11.0, 22.0, 33.0]).as_slice()
    );
}

#[test]
fn runtime_elementwise_all_group_tails_validate_and_match_oracle() {
    let (types, function, signature) = build(1, 0);
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let program = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &target,
            KernelTier::Default,
            Determinism::default(),
        )
        .expect("runtime add lowers");
        radix_kir::validate(&program, &target).expect("runtime add validates");
        let width = radix_kir_lower::lane::lane_workgroup_for_target(&target);
        assert_eq!(
            program.stages[0].launch,
            Launch::linear(
                Size::lit(width),
                Size::extent("b2", 0)
                    .div_ceil(Size::lit(4))
                    .div_ceil(Size::lit(width)),
            )
        );
        for count in [0_usize, 1, 2, 3, 4, 5, 6, 7, 8, 255, 256, 257, 258, 259] {
            let left: Vec<f32> = (0..count).map(|i| i as f32 - 100.0).collect();
            let right: Vec<f32> = (0..count).map(|i| (i % 11) as f32 * 0.5).collect();
            let expected: Vec<f32> = left.iter().zip(&right).map(|(a, b)| a + b).collect();
            let mut memory = Memory::new()
                .with_buffer(
                    "b0",
                    Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&left)),
                )
                .with_buffer(
                    "b1",
                    Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&right)),
                )
                .with_buffer("b2", Buffer::zeroed(radix_kir::ScalarType::F32, count))
                .with_extent("b0", 0, count as u64)
                .with_extent("b1", 0, count as u64)
                .with_extent("b2", 0, count as u64);
            let execution = run(&program, &mut memory).expect("oracle runs");
            assert!(
                execution.fault.is_none(),
                "count {count}: {:?}",
                execution.fault
            );
            assert_eq!(
                memory.buffer("b2").unwrap().bytes(),
                bytes(&expected),
                "count {count}"
            );
        }
    }
}

#[test]
fn a_rank_two_same_shape_runtime_add_launches_over_the_extent_product() {
    let (types, function, signature) = build(2, 0);
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"));
    let stage = &program.stages[0];
    for name in ["b0", "b1", "b2"] {
        for axis in 0..2 {
            assert!(
                stage.params().contains(&Param::extent(name, axis)),
                "run-time axis {axis} of {name} is an extent parameter"
            );
        }
    }
    let total = Size::extent("b2", 0).times(Size::extent("b2", 1));
    assert_eq!(
        stage.launch,
        Launch::linear(
            Size::lit(64),
            total.div_ceil(Size::lit(4)).div_ceil(Size::lit(64))
        )
    );
}

#[test]
fn a_runtime_trailing_suffix_bias_reads_modulo_its_runtime_extent() {
    let (types, function, signature) = build_bias();
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap_or_else(|error| panic!("the suffix-bias kernel does not lower: {error:?}"));
    let body = &program.stages[0].kernel().expect("kernel stage").body;
    let debug = format!("{body:?}");
    assert!(debug.contains("Arith(Rem"), "bias index uses rem: {debug}");
    assert!(
        debug.contains("ExtentOf { buffer: \"b1\", axis: 0 }")
            && debug.contains("buffer: \"b1\", axis: 0"),
        "bias index uses its own run-time extent: {debug}"
    );

    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(
                radix_kir::ScalarType::F32,
                bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            ),
        )
        .with_buffer(
            "b1",
            Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&[10.0, 20.0, 30.0])),
        )
        .with_buffer("b2", Buffer::zeroed(radix_kir::ScalarType::F32, 6))
        .with_extent("b0", 0, 2)
        .with_extent("b0", 1, 3)
        .with_extent("b1", 0, 3)
        .with_extent("b2", 0, 2)
        .with_extent("b2", 1, 3);
    let execution = run(&program, &mut memory).expect("the oracle runs the lowered bias kernel");
    assert!(execution.fault.is_none(), "fault: {:?}", execution.fault);
    assert_eq!(
        memory.buffer("b2").expect("the output buffer").bytes(),
        bytes(&[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]).as_slice()
    );
}

#[test]
fn a_multi_axis_runtime_suffix_bias_uses_the_product_of_its_extents() {
    let (types, function, signature) = build_multi_axis_bias();
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let program = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap_or_else(|error| panic!("the multi-axis suffix-bias kernel does not lower: {error:?}"));
    let debug = format!(
        "{:?}",
        program.stages[0].kernel().expect("kernel stage").body
    );
    assert!(
        debug.contains("Arith(Rem"),
        "bias uses a modulo index: {debug}"
    );
    assert!(
        debug.contains("Arith(Mul")
            && debug.contains("ExtentOf { buffer: \"b1\", axis: 0 }")
            && debug.contains("ExtentOf { buffer: \"b1\", axis: 1 }"),
        "the divisor is the product of both bias extents: {debug}"
    );
}

#[test]
fn a_runtime_prefix_or_ambiguous_operand_is_refused_by_name() {
    for (label, built) in [("prefix", build_prefix()), ("ambiguous", build_ambiguous())] {
        let (types, function, signature) = built;
        let context = MirValidationContext::new(&types);
        let kernel = kernel(&types, &function, &signature, &context);
        let error = lower_tensor_kernel(
            &kernel,
            &CollectionKernelPlan::Elementwise,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::default(),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("not a trailing suffix"),
            "{label}: {error}"
        );
    }
}

#[test]
fn a_runtime_operand_that_is_not_same_shape_or_trailing_suffix_is_refused_by_name() {
    // `b`'s axes use the second size symbol, so `[N] o ⇇ [N] a + [M] b` is not
    // the same shape and its element cannot be the lane's.
    let (types, function, signature) = build(1, 1);
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let error = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect_err("a run-time broadcast that is not a trailing suffix is refused");
    assert!(
        error.to_string().contains("not a trailing suffix"),
        "{error}"
    );
}

fn build_single_op_runtime_return(
    rank: u32,
    op: MirCollectionOp,
    return_tensor: bool,
) -> (TypeTable, MirFunction, MirKernelSignature) {
    build_single_op_runtime_return_width(rank, op, return_tensor, NumericWidth::F32)
}

fn build_single_op_runtime_return_width(
    rank: u32,
    op: MirCollectionOp,
    return_tensor: bool,
    width: NumericWidth,
) -> (TypeTable, MirFunction, MirKernelSignature) {
    let mut types = TypeTable::new();
    let axes: Vec<_> = (0..rank).map(|axis| (0, axis)).collect();
    let (input_ty, elems) = runtime_tensor_axes_width(&mut types, &axes, width);
    let elem_ty = elems[0];
    let return_ty = if return_tensor {
        runtime_tensor_axes_width(&mut types, &[(0, 1), (0, 0)], width).0
    } else {
        elem_ty
    };
    let extent = mir(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(A),
            name: None,
            ty: input_ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(A),
            name: None,
            ty: input_ty,
            mutable: false,
            span: Span::default(),
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: return_ty,
            span: Span::default(),
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(op),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(A)))],
                        return_ty,
                    },
                },
                span: Span::default(),
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let extra_inputs = (0..rank)
        .map(|axis| MirKernelResource {
            group: 0,
            binding: 2 + axis,
            kind: MirKernelResourceKind::TensorAxisExtent {
                tensor_binding: 0,
                axis,
            },
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty: extent,
            element_count: 1,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        })
        .collect();
    let signature = MirKernelSignature {
        function: function.id,
        input: MirKernelResource {
            group: 0,
            binding: 0,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Input,
            access: MirKernelResourceAccess::Read,
            element_ty: elem_ty,
            element_count: RUNTIME_SHAPED_ELEMENT_COUNT,
            source_local: Some(MirLocalId(A)),
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_inputs,
        // Non-parameter runtime-shaped result (tree-reduction partials or returned transpose).
        output: MirKernelResource {
            group: 0,
            binding: 1,
            kind: MirKernelResourceKind::StorageBuffer,
            role: MirKernelResourceRole::Output,
            access: MirKernelResourceAccess::Write,
            element_ty: elem_ty,
            element_count: RUNTIME_SHAPED_ELEMENT_COUNT,
            source_local: None,
            source_name: None,
            reduced_projection: None,
            class_origin: None,
        },
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 128, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    (types, function, signature)
}

/// The fold workgroup of `runtime_reduction_plan`: one partial per group.
const REDUCTION_WORKGROUP: u32 = 128;

fn runtime_reduction_plan(op: ReduceOp) -> CollectionKernelPlan {
    CollectionKernelPlan::TreeReduction(ReductionPlan {
        op,
        length: RUNTIME_SHAPED_ELEMENT_COUNT,
        workgroup_x: REDUCTION_WORKGROUP,
        partials: RUNTIME_SHAPED_ELEMENT_COUNT,
        shared_memory: SharedMemoryLayout {
            element_byte_width: 4,
            slot_count: 128,
            buffer_name: "partials".to_owned(),
        },
        barriers: Vec::new(),
        oob_padding: OobPaddingPolicy::ZeroFill,
    })
}

#[test]
fn runtime_tree_reduction_with_non_param_partials_lowers_and_runs_across_targets() {
    for (op, collection_op, expected) in [
        (ReduceOp::Sum, MirCollectionOp::Sum, 15.0_f32),
        (ReduceOp::Mean, MirCollectionOp::TensorMean, 3.0_f32),
    ] {
        let (types, function, signature) = build_single_op_runtime_return(1, collection_op, false);
        let context = MirValidationContext::new(&types);
        let kernel = kernel(&types, &function, &signature, &context);
        let plan = runtime_reduction_plan(op);

        for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
            let program = lower_tensor_kernel(
                &kernel,
                &plan,
                &target,
                KernelTier::Default,
                Determinism::default(),
            )
            .unwrap_or_else(|error| {
                panic!("runtime {op:?} failed to lower for {}: {error}", target.id)
            });
            radix_kir::validate(&program, &target).unwrap_or_else(|errors| {
                panic!(
                    "runtime {op:?} failed KIR validation for {}: {errors:?}",
                    target.id
                )
            });
            let stage = &program.stages[0];
            assert!(
                stage.params().contains(&Param::extent("b0", 0)),
                "source extent parameter missing for {}",
                target.id
            );
            assert_eq!(
                stage.launch.grid[0],
                Size::lit(1)
                    .times(Size::extent("b0", 0))
                    .div_ceil(Size::lit(128))
            );
        }

        let program = lower_tensor_kernel(
            &kernel,
            &plan,
            &Target::cranelift(),
            KernelTier::Default,
            Determinism::default(),
        )
        .expect("runtime reduction lowers for cranelift");
        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(
                    radix_kir::ScalarType::F32,
                    bytes(&[1.0, 3.0, 2.0, 5.0, 4.0]),
                ),
            )
            .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, 1))
            .with_extent("b0", 0, 5);
        let execution = run(&program, &mut memory).expect("oracle runs runtime reduction");
        assert!(execution.fault.is_none(), "fault: {:?}", execution.fault);
        assert_eq!(
            memory.buffer("b1").expect("partials buffer").bytes(),
            bytes(&[expected]).as_slice()
        );
    }
}

#[test]
fn runtime_transpose_with_non_param_result_lowers_and_runs_across_targets() {
    let (types, function, signature) =
        build_single_op_runtime_return(2, MirCollectionOp::TensorTranspose, true);
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let plan = CollectionKernelPlan::Transpose(TransposePlan {
        m: 0,
        n: 0,
        workgroup_x: 64,
        dispatch_x: RUNTIME_SHAPED_ELEMENT_COUNT,
        batched: None,
    });

    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let program = lower_tensor_kernel(
            &kernel,
            &plan,
            &target,
            KernelTier::Default,
            Determinism::default(),
        )
        .unwrap_or_else(|error| {
            panic!(
                "runtime transpose failed to lower for {}: {error}",
                target.id
            )
        });
        radix_kir::validate(&program, &target).unwrap_or_else(|errors| {
            panic!(
                "runtime transpose failed KIR validation for {}: {errors:?}",
                target.id
            )
        });
    }

    let program = lower_tensor_kernel(
        &kernel,
        &plan,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect("runtime transpose lowers for cranelift");
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(
                radix_kir::ScalarType::F32,
                bytes(&[0.0, 1.0, 2.0, 10.0, 11.0, 12.0]),
            ),
        )
        .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, 6))
        .with_extent("b0", 0, 2)
        .with_extent("b0", 1, 3);
    let execution = run(&program, &mut memory).expect("oracle runs runtime transpose");
    assert!(execution.fault.is_none(), "fault: {:?}", execution.fault);
    assert_eq!(
        memory.buffer("b1").expect("output buffer").bytes(),
        bytes(&[0.0, 10.0, 1.0, 11.0, 2.0, 12.0]).as_slice()
    );

    let metal = lower_tensor_kernel(
        &kernel,
        &plan,
        &Target::metal(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect("metal transpose lowers");
    radix_kir::validate(&metal, &Target::metal()).expect("metal tile validates");
    let wgsl_target = Target::wgsl();
    let wgsl = lower_tensor_kernel(
        &kernel,
        &plan,
        &wgsl_target,
        KernelTier::Default,
        Determinism::default(),
    )
    .expect("wgsl lowers");
    radix_kir::validate(&wgsl, &wgsl_target).expect("wgsl validates");
    assert!(
        wgsl.stages[0].kernel().unwrap().shared.is_empty(),
        "runtime grid falls back on a limited target"
    );
    let tiled = metal.stages[0].kernel().expect("kernel stage");
    assert_eq!(tiled.domain, radix_kir::program::KernelDomain::Cooperative);
    assert_eq!(tiled.shared.len(), 1);
    assert!(
        tiled
            .body
            .iter()
            .any(|stmt| matches!(stmt, radix_kir::Stmt::Barrier))
    );
    let fallback = program.stages[0].kernel().expect("kernel stage");
    assert!(fallback.shared.is_empty());
    for program in [&program, &metal] {
        for (rows, cols) in [(32, 32), (33, 35), (35, 33), (1, 33)] {
            let input: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
            let expected: Vec<f32> = (0..cols)
                .flat_map(|col| (0..rows).map(move |row| (row * cols + col) as f32))
                .collect();
            let mut memory = Memory::new()
                .with_buffer(
                    "b0",
                    Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
                )
                .with_buffer(
                    "b1",
                    Buffer::zeroed(radix_kir::ScalarType::F32, rows * cols),
                )
                .with_extent("b0", 0, rows as u64)
                .with_extent("b0", 1, cols as u64);
            let execution = run(&program, &mut memory).expect("oracle runs runtime transpose");
            assert!(
                execution.fault.is_none(),
                "{rows}x{cols}: {:?}",
                execution.fault
            );
            assert_eq!(
                memory.buffer("b1").expect("output buffer").bytes(),
                bytes(&expected).as_slice(),
                "{rows}x{cols}"
            );
        }
    }
}

#[test]
fn runtime_batched_transpose_tiles_multiple_heads() {
    let (types, function, signature) =
        build_single_op_runtime_return(3, MirCollectionOp::TensorTranspose, true);
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let plan = CollectionKernelPlan::Transpose(TransposePlan {
        m: 0,
        n: 0,
        workgroup_x: 64,
        dispatch_x: RUNTIME_SHAPED_ELEMENT_COUNT,
        batched: Some(1),
    });
    let target = Target::metal();
    let program = lower_tensor_kernel(
        &kernel,
        &plan,
        &target,
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    // The runtime tile rides the same literal 32×8 workgroup; its grid holds
    // bound extents: tile columns on x, tile rows on y, batch heads on z.
    assert_eq!(
        program.stages[0].launch.workgroup,
        [Size::lit(32), Size::lit(8), Size::lit(1)]
    );
    assert_eq!(
        program.stages[0].launch.grid,
        [
            Size::extent("b0", 2).div_ceil(Size::lit(32)),
            Size::extent("b0", 1).div_ceil(Size::lit(32)),
            Size::lit(1).times(Size::extent("b0", 0)),
        ]
    );
    let (heads, rows, cols) = (2, 33, 35);
    let input: Vec<f32> = (0..heads * rows * cols).map(|i| i as f32).collect();
    let expected: Vec<f32> = (0..heads)
        .flat_map(|h| {
            (0..cols)
                .flat_map(move |c| (0..rows).map(move |r| (h * rows * cols + r * cols + c) as f32))
        })
        .collect();
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&input)),
        )
        .with_buffer(
            "b1",
            Buffer::zeroed(radix_kir::ScalarType::F32, heads * rows * cols),
        )
        .with_extent("b0", 0, heads as u64)
        .with_extent("b0", 1, rows as u64)
        .with_extent("b0", 2, cols as u64);
    let execution = run(&program, &mut memory).unwrap();
    assert!(execution.fault.is_none(), "{:?}", execution.fault);
    assert_eq!(memory.buffer("b1").unwrap().bytes(), bytes(&expected));
}

#[test]
fn runtime_elementwise_with_non_param_result_remains_refused_by_name() {
    let (types, function, mut signature) = build(1, 0);
    signature.output.source_local = None;
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let error = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect_err("runtime elementwise with non-param result stays refused");
    assert!(
        error
            .to_string()
            .contains("a run-time shaped result that is not a parameter"),
        "{error}"
    );
}

#[test]
fn runtime_axis_reduction_remains_refused_by_name() {
    let (types, function, signature) = build(2, 0);
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let plan = CollectionKernelPlan::AxisReduction(AxisReductionPlan {
        op: ReduceOp::Sum,
        axis: 1,
        projection: ReducedProjection {
            axis_extent: 1,
            inner_stride: 1,
        },
    });
    let error = lower_tensor_kernel(
        &kernel,
        &plan,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .expect_err("runtime axis reduction stays refused");
    assert!(
        error
            .to_string()
            .contains("a run-time shaped axis-reduction plan"),
        "{error}"
    );
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

#[test]
fn runtime_computed_reduction_runs_and_rejects_unmatched_shape() {
    let (mut types, mut function, signature) =
        build_single_op_runtime_return(1, MirCollectionOp::TensorMean, false);
    let input_ty = function.params[0].ty;
    function.temps.push(MirTemp {
        id: MirTempId(1),
        ty: input_ty,
        span: Span::default(),
    });
    function.blocks[0].statements.insert(
        0,
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::temp(MirTempId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMul),
                    args: vec![MirOperand::Place(MirPlace::local(MirLocalId(A))); 2],
                    return_ty: input_ty,
                },
            },
            span: Span::default(),
        },
    );
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[1].kind {
        call.args = vec![MirOperand::Temp(MirTempId(1))];
    }
    let plan = runtime_reduction_plan(ReduceOp::Mean);
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let context = MirValidationContext::new(&types);
        let kernel = kernel(&types, &function, &signature, &context);
        let program = lower_tensor_kernel(
            &kernel,
            &plan,
            &target,
            KernelTier::Default,
            Determinism::default(),
        )
        .unwrap();
        radix_kir::validate(&program, &target).unwrap();
        if target == Target::cranelift() {
            radix_kir_clif::kir::ClifPrinter
                .print(&program, &target)
                .unwrap();
            let mut memory = Memory::new()
                .with_buffer(
                    "b0",
                    Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&[1.0, 2.0, 3.0, 4.0])),
                )
                .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, 1))
                .with_extent("b0", 0, 4);
            let execution = run(&program, &mut memory).unwrap();
            assert!(execution.fault.is_none(), "{:?}", execution.fault);
            assert_eq!(memory.buffer("b1").unwrap().bytes(), bytes(&[7.5]));
            let mut memory = Memory::new()
                .with_buffer(
                    "b0",
                    Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&vec![1.0; 300])),
                )
                .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, 3))
                .with_extent("b0", 0, 300);
            assert!(run(&program, &mut memory).unwrap().fault.is_none());
            let expected = [128.0_f32 / 300.0, 128.0 / 300.0, 44.0 / 300.0];
            assert_eq!(memory.buffer("b1").unwrap().bytes(), bytes(&expected));
        } else if target == Target::metal() {
            radix_kir::validate(&program, &target).unwrap();
        }
    }
    let (unmatched, _) = runtime_tensor(&mut types, 1, 1);
    function.temps[1].ty = unmatched;
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let error = lower_tensor_kernel(
        &kernel,
        &plan,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("without a matching parameter shape"),
        "{error}"
    );
}

/// The mse form at run-time extents, over two tensor parameters: `a - b`,
/// then `⊙` over the residual, then one whole-tensor collection `op` over the
/// squared residual, returned as the scalar result.
fn build_runtime_mse(op: MirCollectionOp) -> (TypeTable, MirFunction, MirKernelSignature) {
    let (types, mut function, mut signature) = build_single_op_runtime_return(2, op, false);
    let tensor = function.params[0].ty;
    let mut param = function.params[0].clone();
    param.local = MirLocalId(B);
    function.params.push(param);
    let mut local = function.locals[0].clone();
    local.id = MirLocalId(B);
    function.locals.push(local);
    let mut resource = signature.input.clone();
    resource.binding = 2;
    resource.source_local = Some(MirLocalId(B));
    signature.extra_inputs.push(resource);
    function.temps.extend([1, 2].map(|id| MirTemp {
        id: MirTempId(id),
        ty: tensor,
        span: Span::default(),
    }));
    let call = |id, op, args| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(id))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args,
                return_ty: tensor,
            },
        },
        span: Span::default(),
    };
    function.blocks[0].statements.insert(
        0,
        call(
            1,
            MirCollectionOp::TensorSub,
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(A))),
                MirOperand::Place(MirPlace::local(MirLocalId(B))),
            ],
        ),
    );
    function.blocks[0].statements.insert(
        1,
        call(
            2,
            MirCollectionOp::TensorMul,
            vec![MirOperand::Temp(MirTempId(1)); 2],
        ),
    );
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[2].kind {
        call.args = vec![MirOperand::Temp(MirTempId(2))];
    }
    (types, function, signature)
}

#[test]
fn runtime_computed_reduction_two_parameters_two_axes() {
    let (types, function, signature) = build_runtime_mse(MirCollectionOp::TensorMean);
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let target = Target::cranelift();
    let program = lower_tensor_kernel(
        &kernel,
        &runtime_reduction_plan(ReduceOp::Mean),
        &target,
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    radix_kir_clif::kir::ClifPrinter
        .print(&program, &target)
        .unwrap();
    let mut memory = Memory::new()
        .with_buffer(
            "b0",
            Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&[1.0, 2.0, 3.0, 4.0])),
        )
        .with_buffer(
            "b2",
            Buffer::from_bytes(radix_kir::ScalarType::F32, bytes(&[0.0, 1.0, 1.0, 2.0])),
        )
        .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, 1))
        .with_extent("b0", 0, 2)
        .with_extent("b0", 1, 2)
        .with_extent("b2", 0, 2)
        .with_extent("b2", 1, 2);
    assert!(run(&program, &mut memory).unwrap().fault.is_none());
    assert_eq!(memory.buffer("b1").unwrap().bytes(), bytes(&[2.5]));
}

/// `sum(b ⊙ b)` at run-time extents over two tensor parameters of different
/// symbolic shapes: `a` uses axes (0,0),(0,1) and `b` uses (1,0),(1,1). The
/// computed operand comes from `b`, so the operand stage and the fold must both
/// size from `b`'s extents, not from the kernel's first input.
fn build_runtime_reduction_over_the_second_input() -> (TypeTable, MirFunction, MirKernelSignature) {
    let (mut types, mut function, mut signature) =
        build_single_op_runtime_return(2, MirCollectionOp::Sum, false);
    let (b_ty, _) = runtime_tensor(&mut types, 1, 2);
    let mut param = function.params[0].clone();
    param.local = MirLocalId(B);
    param.ty = b_ty;
    function.params.push(param);
    let mut local = function.locals[0].clone();
    local.id = MirLocalId(B);
    local.ty = b_ty;
    function.locals.push(local);
    let mut resource = signature.input.clone();
    resource.binding = 2;
    resource.source_local = Some(MirLocalId(B));
    signature.extra_inputs.push(resource);
    function.temps.push(MirTemp {
        id: MirTempId(1),
        ty: b_ty,
        span: Span::default(),
    });
    let square = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMul),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(B))); 2],
                return_ty: b_ty,
            },
        },
        span: Span::default(),
    };
    function.blocks[0].statements.insert(0, square);
    if let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[1].kind {
        call.args = vec![MirOperand::Temp(MirTempId(1))];
    }
    (types, function, signature)
}

#[test]
fn runtime_computed_reduction_sizes_scratch_and_fold_from_the_operand_source() {
    let (types, function, signature) = build_runtime_reduction_over_the_second_input();
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let target = Target::cranelift();
    let program = lower_tensor_kernel(
        &kernel,
        &runtime_reduction_plan(ReduceOp::Sum),
        &target,
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap();
    radix_kir::validate(&program, &target).unwrap();
    // The operand scratch and the fold's bound length both name `b2`, the
    // selected source, never the first input `b0`.
    let operand = program
        .scratch
        .iter()
        .find(|scratch| scratch.name == "reduction_operand")
        .expect("the computed operand's scratch");
    assert!(
        format!("{:?}", operand.len).contains("b2"),
        "the operand scratch sizes from the selected source: {:?}",
        operand.len
    );
    let bound = program
        .stages
        .iter()
        .filter_map(|stage| stage.kernel())
        .flat_map(|stage| stage.body.iter())
        .find_map(|statement| match statement {
            radix_kir::Stmt::Let { value, .. } if format!("{value:?}").contains("b2") => {
                Some(format!("{value:?}"))
            }
            _ => None,
        })
        .expect("the fold binds its length from the selected source");
    assert!(!bound.contains("b0"), "the bound length reads b2: {bound}");
    // A is 2×2 and B is 3×4: different symbolic shapes and different actual
    // extents. Only B's squares are folded, so the total cannot come from A.
    let a = [1.0_f32, 2.0, 3.0, 4.0];
    let b: Vec<f32> = (1..=12).map(|value| value as f32).collect();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&a))
        .with_buffer("b2", Buffer::from_f32(&b))
        .with_buffer("b1", Buffer::zeroed(radix_kir::ScalarType::F32, 1))
        .with_extent("b0", 0, 2)
        .with_extent("b0", 1, 2)
        .with_extent("b2", 0, 3)
        .with_extent("b2", 1, 4);
    let execution = run(&program, &mut memory).unwrap();
    assert!(execution.fault.is_none(), "{:?}", execution.fault);
    let expected: f32 = b.iter().map(|value| value * value).sum();
    assert_eq!(memory.buffer("b1").unwrap().f32s(), &[expected]);
}

#[test]
fn runtime_f64_transpose_tile_and_shared_memory_fallback() {
    let (types, function, signature) = build_single_op_runtime_return_width(
        2,
        MirCollectionOp::TensorTranspose,
        true,
        NumericWidth::F64,
    );
    let context = MirValidationContext::new(&types);
    let kernel = kernel(&types, &function, &signature, &context);
    let plan = CollectionKernelPlan::Transpose(TransposePlan {
        m: 0,
        n: 0,
        workgroup_x: 64,
        dispatch_x: RUNTIME_SHAPED_ELEMENT_COUNT,
        batched: None,
    });
    let mut target = Target::nvptx_sm80();
    target.max_grid = [u64::from(u32::MAX); 3];
    let mut limited = target.clone();
    limited.shared_bytes = 32 * 33 * 4;
    for (target, tiled) in [(&target, true), (&limited, false)] {
        let program = lower_tensor_kernel(
            &kernel,
            &plan,
            target,
            KernelTier::Default,
            Determinism::default(),
        )
        .unwrap();
        radix_kir::validate(&program, target).unwrap();
        let stage = program.stages[0].kernel().unwrap();
        assert_eq!(!stage.shared.is_empty(), tiled);
        let (rows, cols) = (33, 35);
        let input: Vec<f64> = (0..rows * cols).map(|v| v as f64 + 0.25).collect();
        let input_bytes: Vec<u8> = input.iter().flat_map(|v| v.to_le_bytes()).collect();
        let expected: Vec<u8> = (0..cols)
            .flat_map(|c| (0..rows).flat_map(move |r| ((r * cols + c) as f64 + 0.25).to_le_bytes()))
            .collect();
        let mut memory = Memory::new()
            .with_buffer(
                "b0",
                Buffer::from_bytes(radix_kir::ScalarType::F64, input_bytes),
            )
            .with_buffer(
                "b1",
                Buffer::zeroed(radix_kir::ScalarType::F64, rows * cols),
            )
            .with_extent("b0", 0, rows as u64)
            .with_extent("b0", 1, cols as u64);
        let execution = run(&program, &mut memory).unwrap();
        assert!(execution.fault.is_none());
        assert_eq!(memory.buffer("b1").unwrap().bytes(), expected.as_slice());
    }

    // AMDGCN omits Float64, so validating the lowered f64 transpose on gfx942 fails closed.
    let amd = Target::amdgcn_gfx942();
    let amd_program = lower_tensor_kernel(
        &kernel,
        &plan,
        &amd,
        KernelTier::Default,
        Determinism::default(),
    )
    .unwrap();
    let errors = radix_kir::validate(&amd_program, &amd).unwrap_err();
    assert!(
        errors.iter().any(|e| e.to_string().contains("float64")),
        "expected float64 refusal on amdgcn-gfx942, got {errors:?}"
    );
}

#[test]
fn runtime_integer_transpose_tile_and_fallback() {
    for (width, scalar) in [
        (NumericWidth::I32, radix_kir::ScalarType::I32),
        (NumericWidth::U32, radix_kir::ScalarType::U32),
    ] {
        let (types, function, signature) =
            build_single_op_runtime_return_width(2, MirCollectionOp::TensorTranspose, true, width);
        let context = MirValidationContext::new(&types);
        let kernel = kernel(&types, &function, &signature, &context);
        let plan = CollectionKernelPlan::Transpose(TransposePlan {
            m: 0,
            n: 0,
            workgroup_x: 64,
            dispatch_x: RUNTIME_SHAPED_ELEMENT_COUNT,
            batched: None,
        });
        let target = Target::amdgcn_gfx942();
        let mut limited = target.clone();
        limited.shared_bytes = 0;
        for (target, tiled) in [(&target, true), (&limited, false)] {
            let program = lower_tensor_kernel(
                &kernel,
                &plan,
                target,
                KernelTier::Default,
                Determinism::default(),
            )
            .unwrap();
            radix_kir::validate(&program, target).unwrap();
            assert_eq!(
                !program.stages[0].kernel().unwrap().shared.is_empty(),
                tiled
            );
            let (rows, cols) = (33, 35);
            let value = |i: usize| (i as u32).wrapping_mul(0x9e3779b9);
            let input: Vec<u8> = (0..rows * cols)
                .flat_map(|i| value(i).to_le_bytes())
                .collect();
            let expected: Vec<u8> = (0..cols)
                .flat_map(|c| (0..rows).flat_map(move |r| value(r * cols + c).to_le_bytes()))
                .collect();
            let mut memory = Memory::new()
                .with_buffer("b0", Buffer::from_bytes(scalar, input))
                .with_buffer("b1", Buffer::zeroed(scalar, rows * cols))
                .with_extent("b0", 0, rows as u64)
                .with_extent("b0", 1, cols as u64);
            assert!(run(&program, &mut memory).unwrap().fault.is_none());
            assert_eq!(memory.buffer("b1").unwrap().bytes(), expected.as_slice());
        }
    }
}
