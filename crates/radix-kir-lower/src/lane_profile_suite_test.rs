use crate::LowerError;
use crate::lane::{LaneKernel, lower_lane_kernel};
use radix_kir::{Determinism, KernelTier, Target};
use radix_lexer::Span;
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFilumForm, MirFilumReduceOp, MirFunction, MirFunctionId,
    MirIntrinsic, MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess,
    MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProjection, MirReduceOp,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeTable};

fn reduction(op: MirReduceOp) -> MirFilumReduceOp {
    MirFilumReduceOp {
        virtual_domain: None,
        ordered: false,
        op,
        form: MirFilumForm::Nested,
        filum_binder: None,
        term_binder: MirLocalId(0),
        term_binder_name: None,
        coordinates: Vec::new(),
        lane_width: 256,
        term_body: Vec::new(),
        term_captures: None,
        term_result: MirLocalId(0),
        term_ty: MirType::semantic(radix_types::TypeId(0)),
        group: None,
    }
}

fn nested_site<'a>(
    types: &'a mut TypeTable,
    reduction: MirFilumReduceOp,
    args: Vec<MirOperand>,
) -> (
    MirFunction,
    MirKernelSignature,
    radix_mir::MirValidationContext<'a>,
) {
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let source_shape = types.intern_index(IndexExpr::Literal(1));
    let output_shape = types.intern_index(IndexExpr::Literal(1));
    let source_ty =
        MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), source_shape)));
    let output_ty =
        MirType::semantic(types.intern(Type::Tensor(f32_ty.semantic_id(), output_shape)));
    let unit_ty = MirType::semantic(types.primitive(Primitive::Void));
    let reduce = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(reduction),
                args,
                return_ty: f32_ty,
            },
        },
        span: Span::default(),
    };
    let store = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
            },
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
                ty: f32_ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: source_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: output_ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: vec![MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: f32_ty,
            mutable: true,
            span: Span::default(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![reduce, store],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: unit_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, local, ty, count, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count: count,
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
            radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            1,
            f32_ty,
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 256, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let context = radix_mir::MirValidationContext::new(types);
    (function, signature, context)
}

fn sum_program_for_target(coalesce: Option<f32>, target: &Target) -> radix_kir::Program {
    let mut types = TypeTable::new();
    let mut nested = reduction(MirReduceOp::Sum);
    nested.term_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let mut args = vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))];
    if let Some(value) = coalesce {
        args.push(MirOperand::Constant(MirConstant::Float(f64::from(value))));
    }
    let (function, signature, context) = nested_site(&mut types, nested, args);
    let kernel = LaneKernel {
        name: "nested_sum",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: Some(256),
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_lane_kernel(&kernel, target, KernelTier::Default, Determinism::Bounded)
        .expect("an element-only nested sum lowers")
}

#[path = "lane/body_loop_test.rs"]
mod body_loop_test;
#[path = "lane/body_profile_test.rs"]
mod body_profile_test;
#[path = "lane/recoverable_cooperative_test.rs"]
mod recoverable_cooperative_test;
#[path = "lane/recoverable_spanned_test.rs"]
mod recoverable_spanned_test;
#[path = "lane/targeted_control_test.rs"]
mod targeted_control_test;
