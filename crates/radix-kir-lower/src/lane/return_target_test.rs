//! A scalar multi-block kernel (branch to a constant-text throw, else a
//! returned value) lowers through the one-lane route: the returned value is
//! stored into the output binding's one cell, and the tensor route still
//! refuses the same body by its one-block form.

use super::*;
use crate::CollectionKernelPlan;
use radix_kir::ir::Place;
use radix_kir::program::KernelDomain;
use radix_kir::{KernelTier, Stmt};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirInterner,
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind,
    MirType, MirValidationContext, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

fn resource(
    binding: u32,
    role: MirKernelResourceRole,
    access: MirKernelResourceAccess,
    ty: MirType,
    source_local: Option<MirLocalId>,
) -> MirKernelResource {
    MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: ty,
        element_count: 1,
        source_local,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    }
}

/// `k(f32 x) -> f32` with `⇥ textus`: `si x < 0.0 { iace 'negative' } redde x`
/// as three MIR blocks (entry, fault, return).
fn branch_or_throw(
    f32_ty: MirType,
    bool_ty: MirType,
    text_ty: MirType,
    text: radix_lexer::Symbol,
) -> MirFunction {
    let statement = |kind| MirStatement {
        kind,
        span: Span::default(),
    };
    let block = |id, statements, kind| MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator {
            kind,
            span: Span::default(),
        },
        span: Span::default(),
    };
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: f32_ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: bool_ty,
            mutable: true,
            span: Span::default(),
        }],
        temps: Vec::new(),
        blocks: vec![
            block(
                0,
                vec![statement(MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Lt,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::Float(0.0)),
                        },
                        ty: bool_ty,
                        span: Span::default(),
                    },
                })],
                MirTerminatorKind::Branch {
                    condition: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    then_block: MirBlockId(1),
                    else_block: MirBlockId(2),
                },
            ),
            block(
                1,
                Vec::new(),
                MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(text))),
            ),
            block(
                2,
                Vec::new(),
                MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(MirLocalId(0))))),
            ),
        ],
        return_ty: f32_ty,
        error_ty: Some(text_ty),
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn has_statement(block: &[Stmt], wanted: &dyn Fn(&Stmt) -> bool) -> bool {
    block.iter().any(|statement| match statement {
        Stmt::If {
            then_block,
            else_block,
            ..
        } => has_statement(then_block, wanted) || has_statement(else_block, wanted),
        Stmt::Loop { body } => has_statement(body, wanted),
        other => wanted(other),
    })
}

#[test]
fn a_multi_block_scalar_kernel_returns_into_its_output_cell() {
    let mut types = TypeTable::new();
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let bool_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let text_ty = MirType::semantic(types.primitive(Primitive::String));
    let mut interner = Interner::new();
    let text = interner.intern("negative");
    let function = branch_or_throw(f32_ty, bool_ty, text_ty, text);
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            f32_ty,
            Some(MirLocalId(0)),
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            f32_ty,
            None,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    let recoverable = [(0u32, "negative".to_owned())];
    let kernel = LaneKernel {
        name: "k",
        function: &function,
        signature: &signature,
        context: &context,
        domain: 0,
        rank: 0,
        nested_workgroup: None,
        functions: &[],
        recoverable: &recoverable,
        checked_slots: &[],
    };
    let target = Target::cranelift();
    let program =
        lower_single_lane_kernel(&kernel, &target, KernelTier::Default, Determinism::Bounded)
            .unwrap_or_else(|error| panic!("a scalar multi-block kernel lowers: {error}"));
    let [stage] = program.stages.as_slice() else {
        panic!("a single-lane program has one stage");
    };
    assert_eq!(
        stage.kernel().map(|kernel| kernel.domain),
        Some(KernelDomain::Cooperative)
    );
    let body = &stage.kernel().expect("a lane kernel stage").body;
    assert!(
        has_statement(body, &|statement| matches!(
            statement,
            Stmt::Store {
                target: Place::Buffer { param, .. },
                ..
            } if param == "b1"
        )),
        "the returned value is stored into the output buffer"
    );
    assert!(
        has_statement(body, &|statement| matches!(
            statement,
            Stmt::Fault(record) if record.code == 0
        )),
        "the constant-text throw reports its recoverable slot"
    );

    // The tensor route's one-block form still refuses the same body.
    let error = lower_tensor_kernel(
        &kernel,
        &CollectionKernelPlan::Elementwise,
        &target,
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect_err("the tensor route refuses a multi-block body");
    assert!(matches!(
        error,
        LowerError::Unsupported {
            class: RefusalClass::NotYet,
            ..
        }
    ));
}

#[test]
fn a_source_less_output_is_refused_off_the_one_lane_launch() {
    let mut types = TypeTable::new();
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let context = MirValidationContext::new(&types);
    let signature = MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            f32_ty,
            Some(MirLocalId(0)),
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            f32_ty,
            None,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: f32_ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: f32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    };
    let kernel = LaneKernel {
        name: "k",
        function: &function,
        signature: &signature,
        context: &context,
        domain: 0,
        rank: 0,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    let error = lower_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .expect_err("a lane grid binds no source-less output");
    assert!(matches!(
        error,
        LowerError::Unsupported {
            class: RefusalClass::Internal,
            ..
        }
    ));
}
