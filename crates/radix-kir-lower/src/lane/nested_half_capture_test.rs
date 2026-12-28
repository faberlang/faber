//! Nested half capture specialization matches an ordinary scalar binding.
use super::super::{LaneKernel, lower_lane_kernel};
use radix_kir::{Determinism, KernelTier, ScalarType, Target};
use radix_kir_oracle::{Buffer, Memory, Value};
use radix_mir::*;
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

fn run_capture(format: NumericWidth, literal: MirConstant, stored: f32, specialized: bool) -> f32 {
    let mut types = TypeTable::new();
    let half = MirType::semantic(types.sized_numeric(Primitive::Float, format));
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let shape = types.intern_index(IndexExpr::Literal(1));
    let tensor = MirType::semantic(types.tensor_with_shape(f32_ty.semantic_id(), shape));
    let span = radix_lexer::Span::default();
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    };
    let helper = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![param(0, half), param(1, f32_ty)],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                    MirLocalId(0),
                )))),
                span,
            },
            span,
        }],
        return_ty: half,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let capture = if specialized {
        MirOperand::Constant(literal)
    } else {
        MirOperand::Place(MirPlace::local(MirLocalId(2)))
    };
    let reduction = MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op: MirReduceOp::Sum,
        form: MirFilumForm::Nested,
        filum_binder: None,
        term_binder: MirLocalId(1),
        term_binder_name: None,
        coordinates: vec![],
        lane_width: 256,
        term_body: vec![],
        term_captures: Some(1),
        term_result: MirLocalId(0),
        term_ty: half,
        group: None,
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, tensor), param(1, tensor), param(2, half)],
        locals: vec![MirLocal {
            id: MirLocalId(3),
            name: None,
            ty: f32_ty,
            mutable: true,
            span,
        }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::local(MirLocalId(3))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ThreadReduce(reduction),
                            args: vec![
                                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                capture,
                                MirOperand::Constant(MirConstant::Function(MirFunctionId(1))),
                            ],
                            return_ty: f32_ty,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                                MirConstant::Int(0),
                            ))],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(
                                MirLocalId(3),
                            ))),
                            ty: f32_ty,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: unit,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, local, ty, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count: if binding == 0 {
            radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT
        } else {
            1
        },
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            0,
            f32_ty,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        output: resource(
            1,
            1,
            f32_ty,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_inputs: vec![resource(
            2,
            2,
            half,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        )],
        extra_outputs: vec![],
        accumulation_buffers: vec![],
        builtin_inputs: vec![],
        called_builtins: vec![],
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = MirValidationContext::new(&types);
    let functions = [helper];
    let kernel = LaneKernel {
        name: "nested_half",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: Some(256),
        functions: &functions,
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_lane_kernel(
        &kernel,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap();
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_f32(&[0.0]))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1))
        .with_extent("b0", 0, 1)
        .with_scalar("b2", Value::F32(stored));
    radix_kir_oracle::run(&program, &mut memory).unwrap();
    let Value::F32(result) = memory.buffer("b1").unwrap().read(0).unwrap() else {
        panic!("expected f32")
    };
    result
}

#[test]
fn nested_half_constant_captures_match_generic() {
    for format in [NumericWidth::F16, NumericWidth::BF16] {
        for (literal, stored) in [
            (MirConstant::Float(1.0 + 1.0 / 4096.0), 1.0),
            (MirConstant::Float(1.0), 1.0),
            (MirConstant::Int(2049), 2048.0),
            (MirConstant::UInt(2049), 2048.0),
        ] {
            let generic = run_capture(format, literal.clone(), stored, false);
            let specialized = run_capture(format, literal, stored, true);
            assert_eq!(generic.to_bits(), stored.to_bits(), "{format:?} generic");
            assert_eq!(
                specialized.to_bits(),
                generic.to_bits(),
                "{format:?} specialized"
            );
        }
    }
}
