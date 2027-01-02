//! Boundary identities for reduce-tail refusal paths; full composed fixtures live with the MIR model.
use radix_kir::{Determinism, KernelTier, Target};
use radix_kir_lower::LowerError;
use radix_kir_lower::grid_recipe::{GridOperands, OutOperand};
use radix_kir_lower::lane::LaneKernel;
use radix_kir_lower::reduce_tail::lower_reduce_tail;
use radix_mir::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocalId, MirOperand, MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
    MirWorkgroupSize,
};
use radix_types::{Primitive, TypeTable};
use std::collections::BTreeMap;

fn model(returns_value: bool) -> (TypeTable, MirFunction, MirKernelSignature) {
    let mut types = TypeTable::new();
    let f32 =
        MirType::semantic(types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32));
    let i64 = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let span = radix_lexer::Span::default();
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: if returns_value {
                    MirTerminatorKind::Return(Some(MirOperand::Constant(
                        radix_mir::MirConstant::Int(1),
                    )))
                } else {
                    MirTerminatorKind::Return(None)
                },
                span,
            },
            span,
        }],
        return_ty: if returns_value { i64 } else { vacuum },
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    let resource = |binding, role, access| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: f32,
        element_count: 1,
        source_local: Some(MirLocalId(binding)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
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

fn lower(target: &Target, returns_value: bool, nested_workgroup: Option<u32>) -> LowerError {
    let (types, function, signature) = model(returns_value);
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "tail_refusal",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let operands = GridOperands {
        retained_prefix: None,
        source_dims: None,
        ordered: false,
        declared_body: false,
        term: None,
        group: None,
        group_empty: None,
        group_captures: Vec::new(),
        cpu_only_group_key: false,
        cpu_only_group_copy: false,
        source: Some(0),
        input_record: false,
        virtual_domain: None,
        output: 1,
        op: radix_mir::MirReduceOp::Sum,
        out_index: OutOperand::Scratch,
        output_policy: radix_kir::ir::StorePolicy::Plain,
        value: radix_kir_lower::lane::ReduceValue::Number,
        rank: 1,
        arg_coords: radix_kir_lower::grid_reduce::ArgCoords::Flat,
        preconditions: Vec::new(),
    };
    lower_reduce_tail(
        &kernel,
        &operands,
        (0, 0),
        &BTreeMap::new(),
        target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect_err("the boundary form is refused")
}

#[test]
fn lane_loop_reduce_tail_refusal_has_the_tail_identity() {
    assert_eq!(
        lower(&Target::wgsl(), false, Some(32)),
        LowerError::NotYet {
            recipe: "a grid reduction tail with its own lane loop",
        }
    );
}

#[test]
fn returning_reduce_tail_refusal_has_the_return_identity() {
    assert_eq!(
        lower(&Target::metal(), true, None),
        LowerError::NotYet {
            recipe: "a grid reduction followed by more body that returns a value",
        }
    );
}
