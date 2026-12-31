//! A reused host operand occupies one closure slot and one fused-call argument.

use radix_hir::DefId;
use radix_lexer::Span;
use radix_mir::device::{
    KernelTier, MirDeviceFunctionMetadata, MirDeviceFunctionMetadataMap, MirDeviceRole,
    MirRefusedBackends,
};
use radix_mir::{
    MirBlock, MirBlockId, MirCallee, MirFunction, MirFunctionId, MirFunctionOrigin,
    MirFunctionVisibility, MirIntrinsic, MirKernelShaderStage, MirLiftOp, MirLocal, MirLocalId,
    MirOperand, MirParam, MirParamMode, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirSyntheticFunctionIdentity, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, validate_program,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

use super::device_chain_fusion::fuse_pure_device_chains;

fn tensor_type(extent: u64) -> (TypeTable, MirType) {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(extent));
    let tensor = MirType::semantic(types.tensor_with_shape(element, shape));
    (types, tensor)
}

fn source_kernel(id: u32, tensor: MirType, params: u32, body: MirLiftOp) -> MirFunction {
    let span = Span::default();
    let params: Vec<MirParam> = (0..params)
        .map(|index| MirParam {
            local: MirLocalId(index),
            name: None,
            ty: tensor,
            mode: MirParamMode::Owned,
            span,
        })
        .collect();
    let locals: Vec<MirLocal> = params
        .iter()
        .map(|param| MirLocal {
            id: param.local,
            name: None,
            ty: tensor,
            mutable: false,
            span,
        })
        .collect();
    let args: Vec<MirOperand> = (0..body.arity())
        .map(|index| {
            MirOperand::Place(MirPlace::local(MirLocalId(
                u32::try_from(index).expect("param index"),
            )))
        })
        .collect();
    MirFunction {
        id: MirFunctionId(id),
        source: Some(DefId(id)),
        name: None,
        params,
        locals,
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: tensor,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace::temp(MirTempId(0))),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::TensorLift(body),
                        args,
                        return_ty: tensor,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: Some(MirKernelShaderStage::Compute),
        span,
    }
}

fn kernel_row(id: u32) -> MirDeviceFunctionMetadata {
    MirDeviceFunctionMetadata {
        identity: MirSyntheticFunctionIdentity {
            parent: MirFunctionId(id),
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
        tier: KernelTier::Default,
        prelaunch: None,
        symbol_suffix: None,
        hidden_size_start: None,
    }
}

fn host_call(dest: u32, callee: u32, args: Vec<MirOperand>) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Call {
            destination: Some(MirPlace::temp(MirTempId(dest))),
            callee: MirCallee::Function(MirFunctionId(callee)),
            args,
        },
        span: Span::default(),
    }
}

/// `t = A(first); u = B(t, first, second); return u`, with `first` used twice.
fn host(
    tensor: MirType,
    first: MirOperand,
    second: MirOperand,
    temps: Vec<MirTemp>,
    locals: Vec<MirLocal>,
) -> MirFunction {
    let span = Span::default();
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params: locals
            .iter()
            .map(|local| MirParam {
                local: local.id,
                name: None,
                ty: tensor,
                mode: MirParamMode::Owned,
                span,
            })
            .collect(),
        locals,
        temps,
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                host_call(1, 1, vec![first.clone()]),
                host_call(2, 2, vec![MirOperand::Temp(MirTempId(1)), first, second]),
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
                span,
            },
            span,
        }],
        return_ty: tensor,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

fn local_slot(id: u32, tensor: MirType) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty: tensor,
        mutable: false,
        span: Span::default(),
    }
}

fn temp_slot(id: u32, tensor: MirType) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty: tensor,
        span: Span::default(),
    }
}

fn assert_reused_operand_fuses(
    program: &mut MirProgram,
    types: &TypeTable,
    metadata: &mut MirDeviceFunctionMetadataMap,
) {
    let fused = fuse_pure_device_chains(program, metadata, types);
    assert_eq!(fused, 1, "the two-link chain fuses");

    let host = program
        .functions
        .iter()
        .find(|function| function.id == MirFunctionId(0))
        .expect("host");
    let MirStatementKind::Call { args, callee, .. } = &host.blocks[0].statements[0].kind else {
        panic!("the host window is one fused call");
    };
    assert!(
        matches!(callee, MirCallee::Function(id) if *id != MirFunctionId(1) && *id != MirFunctionId(2))
    );
    assert_eq!(
        args.len(),
        2,
        "one argument per distinct host operand, in first-use order: {args:?}"
    );

    let closure = program
        .functions
        .iter()
        .find(|function| matches!(callee, MirCallee::Function(id) if function.id == *id))
        .expect("closure");
    assert_eq!(
        closure.params.len(),
        args.len(),
        "closure arity matches the fused call"
    );
    assert_eq!(closure.blocks[0].statements.len(), 2);
    let links: Vec<&[MirOperand]> = closure.blocks[0]
        .statements
        .iter()
        .map(|statement| match &statement.kind {
            MirStatementKind::Call { args, .. } => args.as_slice(),
            _ => panic!("the closure body is the two link calls"),
        })
        .collect();
    let slot0 = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    assert_eq!(
        links[0],
        &[slot0.clone()],
        "the first link reads the first parameter"
    );
    assert_eq!(
        links[1],
        &[
            MirOperand::Temp(MirTempId(0)),
            slot0,
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        "the second link reads the same first parameter"
    );

    let context = MirValidationContext::new(types);
    validate_program(program, &context).expect("rewritten MIR validates");
}

#[test]
fn repeated_local_fuses_as_one_argument() {
    let (types, tensor) = tensor_type(4);
    let mut metadata = MirDeviceFunctionMetadataMap::default();
    metadata.insert(MirFunctionId(1), kernel_row(1));
    metadata.insert(MirFunctionId(2), kernel_row(2));
    let mut program = MirProgram {
        functions: vec![
            host(
                tensor,
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Place(MirPlace::local(MirLocalId(1))),
                vec![temp_slot(1, tensor), temp_slot(2, tensor)],
                vec![local_slot(0, tensor), local_slot(1, tensor)],
            ),
            source_kernel(1, tensor, 1, MirLiftOp::Neg),
            source_kernel(2, tensor, 3, MirLiftOp::Add),
        ],
    };
    assert_reused_operand_fuses(&mut program, &types, &mut metadata);
    let host = program
        .functions
        .iter()
        .find(|function| function.id == MirFunctionId(0))
        .expect("host");
    let MirStatementKind::Call { args, .. } = &host.blocks[0].statements[0].kind else {
        unreachable!("asserted above");
    };
    assert_eq!(
        args,
        &[
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ]
    );
}

#[test]
fn repeated_temp_fuses_as_one_argument() {
    let (types, tensor) = tensor_type(4);
    let mut metadata = MirDeviceFunctionMetadataMap::default();
    metadata.insert(MirFunctionId(1), kernel_row(1));
    metadata.insert(MirFunctionId(2), kernel_row(2));
    let mut program = MirProgram {
        functions: vec![
            host(
                tensor,
                MirOperand::Temp(MirTempId(0)),
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                vec![
                    temp_slot(0, tensor),
                    temp_slot(1, tensor),
                    temp_slot(2, tensor),
                ],
                vec![local_slot(0, tensor)],
            ),
            source_kernel(1, tensor, 1, MirLiftOp::Neg),
            source_kernel(2, tensor, 3, MirLiftOp::Add),
        ],
    };
    assert_reused_operand_fuses(&mut program, &types, &mut metadata);
    let host = program
        .functions
        .iter()
        .find(|function| function.id == MirFunctionId(0))
        .expect("host");
    let MirStatementKind::Call { args, .. } = &host.blocks[0].statements[0].kind else {
        unreachable!("asserted above");
    };
    assert_eq!(
        args,
        &[
            MirOperand::Temp(MirTempId(0)),
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
        ]
    );
}
