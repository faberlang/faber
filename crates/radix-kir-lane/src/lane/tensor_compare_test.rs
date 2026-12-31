//! Elementwise `TensorLift(Gt)` writes a bool cell. A group may still read
//! f32 with one wide load; the flags stay four scalar stores.

use super::*;
use radix_kir_oracle::{Buffer, Memory, Value};
use radix_mir::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocal, MirLocalId, MirParam, MirParamMode, MirRuntimeCall, MirStatement, MirTerminator,
    MirTerminatorKind, MirValidationContext, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

fn elementwise_gt_zero_fixture(count: u64) -> (MirFunction, MirKernelSignature, TypeTable) {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let bool_id = types.primitive(Primitive::Bool);
    let void_id = types.primitive(Primitive::Void);
    let shape = types.intern_index(IndexExpr::Literal(count));
    let input_ty = MirType::semantic(types.tensor_with_shape(f32_id, shape));
    let output_ty = MirType::semantic(types.tensor_with_shape(bool_id, shape));
    let input_scalar = MirType::semantic(f32_id);
    let output_scalar = MirType::semantic(bool_id);
    let void_ty = MirType::semantic(void_id);
    let span = radix_lexer::Span::default();
    let params = vec![
        MirParam {
            local: MirLocalId(0),
            name: None,
            ty: input_ty,
            mode: MirParamMode::Owned,
            span,
        },
        MirParam {
            local: MirLocalId(1),
            name: None,
            ty: output_ty,
            mode: MirParamMode::MutRef,
            span,
        },
    ];
    let local = |id, ty, mutable| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable,
        span,
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params,
        locals: vec![local(0, input_ty, false), local(1, output_ty, true)],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::local(MirLocalId(1))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorLift(MirLiftOp::Gt),
                        args: vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            MirOperand::Constant(MirConstant::Float(0.0)),
                        ],
                        return_ty: output_ty,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access, element_ty, source_local| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty,
        element_count: count,
        source_local: Some(MirLocalId(source_local)),
        source_name: Some(format!("b{binding}")),
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            input_scalar,
            0,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            output_scalar,
            1,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize {
            x: count.div_ceil(4),
            y: 1,
            z: 1,
        },
    };
    (function, signature, types)
}

fn elementwise_gt_zero_program(count: u64, target: &Target) -> radix_kir::Program {
    let (function, signature, types) = elementwise_gt_zero_fixture(count);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "elementwise_gt_zero",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap_or_else(|error| panic!("count {count} lowers: {error}"))
}

fn collect_accesses(stmts: &[Stmt], loads: &mut Vec<AccessWidth>, stores: &mut Vec<AccessWidth>) {
    for stmt in stmts {
        match stmt {
            Stmt::Let { value, .. } => {
                if let Expr::Load { width, .. } = value {
                    loads.push(*width);
                }
            }
            Stmt::Store { width, .. } => stores.push(*width),
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                collect_accesses(then_block, loads, stores);
                collect_accesses(else_block, loads, stores);
            }
            Stmt::For { body, .. } | Stmt::Loop { body } => {
                collect_accesses(body, loads, stores);
            }
            _ => {}
        }
    }
}

/// Length 8 is two full groups. Each group reads f32 wide and writes four
/// one-byte flags. PTX emits those stores; the oracle bytes are 1 only where
/// the input is strictly positive, including a negative zero.
#[test]
fn elementwise_gt_keeps_wide_f32_reads_and_scalar_bool_stores() {
    let count = 8u64;
    let target = Target::nvptx_sm80();
    let program = elementwise_gt_zero_program(count, &target);
    radix_kir::validate(&program, &target).unwrap_or_else(|error| panic!("validates: {error:?}"));
    let radix_kir::program::StageWork::Kernel(stage) = &program.stages[0].work else {
        panic!("an elementwise program is a kernel");
    };
    let mut loads = Vec::new();
    let mut stores = Vec::new();
    collect_accesses(&stage.body, &mut loads, &mut stores);
    assert!(
        !loads.is_empty() && loads.iter().all(|width| *width == AccessWidth::W4),
        "wide f32 reads: {loads:?}"
    );
    assert_eq!(
        stores,
        vec![
            AccessWidth::W1,
            AccessWidth::W1,
            AccessWidth::W1,
            AccessWidth::W1
        ],
        "four scalar bool stores: {stores:?}"
    );
    radix_kir::validate(&program, &target)
        .unwrap_or_else(|error| panic!("NVPTX KIR validates: {error:?}"));

    let oracle_target = Target::cranelift();
    let program = elementwise_gt_zero_program(count, &oracle_target);
    // Both groups mix a negative, a zero and a positive. `-0.0` is not greater.
    let inputs = [-1.5f32, 0.0, 2.0, -0.0, -4.0, 0.0, 0.5, 8.0];
    let expected: Vec<u8> = inputs.iter().map(|value| u8::from(*value > 0.0)).collect();
    let mut source = Buffer::zeroed(ScalarType::F32, count as usize);
    for (index, value) in inputs.iter().enumerate() {
        source
            .write(index as i128, &Value::F32(*value), StorePolicy::Plain)
            .unwrap();
    }
    let mut memory = Memory::new()
        .with_buffer("b0", source)
        .with_buffer("b1", Buffer::zeroed(ScalarType::Bool, count as usize));
    radix_kir_oracle::run(&program, &mut memory).unwrap_or_else(|error| panic!("oracle: {error}"));
    assert_eq!(memory.buffer("b1").unwrap().bytes(), expected.as_slice());
}
