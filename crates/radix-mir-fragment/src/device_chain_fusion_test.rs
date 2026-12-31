//! Tests for pure device kernel chain fusion: diamond rereads, copy aliases,
//! pending result copies, valid suffix fusion, and linear single-use chains.

use std::collections::BTreeSet;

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
    MirTerminatorKind, MirType, MirValidationContext, MirValue, MirValueId, MirValueKind,
    validate_program,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, TypeTable};

use super::{StorageKey, fuse_pure_device_chains};

const KERNEL_A: MirFunctionId = MirFunctionId(0);
const KERNEL_B: MirFunctionId = MirFunctionId(1);
const KERNEL_C: MirFunctionId = MirFunctionId(2);
const HOST_FN: MirFunctionId = MirFunctionId(3);

struct TestFixture {
    types: TypeTable,
    tensor_ty: MirType,
}

impl TestFixture {
    fn new() -> Self {
        let mut types = TypeTable::new();
        let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let n8 = types.intern_index(IndexExpr::Literal(8));
        let tensor_id = types.tensor_with_shape(f32_id, n8);
        Self {
            types,
            tensor_ty: MirType::semantic(tensor_id),
        }
    }

    fn unary_kernel(&self, id: MirFunctionId) -> MirFunction {
        let span = Span::default();
        let param_local = MirLocalId(0);
        let out_temp = MirTempId(0);
        MirFunction {
            id,
            source: None,
            name: None,
            params: vec![MirParam {
                local: param_local,
                name: None,
                ty: self.tensor_ty,
                mode: MirParamMode::Owned,
                span,
            }],
            locals: vec![MirLocal {
                id: param_local,
                name: None,
                ty: self.tensor_ty,
                mutable: false,
                span,
            }],
            temps: vec![MirTemp {
                id: out_temp,
                ty: self.tensor_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(out_temp)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TensorLift(MirLiftOp::Neg),
                            args: vec![MirOperand::Place(MirPlace::local(param_local))],
                            return_ty: self.tensor_ty,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(out_temp))),
                    span,
                },
                span,
            }],
            return_ty: self.tensor_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: Some(MirKernelShaderStage::Compute),
            span,
        }
    }

    fn binary_kernel(&self, id: MirFunctionId) -> MirFunction {
        let span = Span::default();
        let left_local = MirLocalId(0);
        let right_local = MirLocalId(1);
        let out_temp = MirTempId(0);
        MirFunction {
            id,
            source: None,
            name: None,
            params: vec![
                MirParam {
                    local: left_local,
                    name: None,
                    ty: self.tensor_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
                MirParam {
                    local: right_local,
                    name: None,
                    ty: self.tensor_ty,
                    mode: MirParamMode::Owned,
                    span,
                },
            ],
            locals: vec![
                MirLocal {
                    id: left_local,
                    name: None,
                    ty: self.tensor_ty,
                    mutable: false,
                    span,
                },
                MirLocal {
                    id: right_local,
                    name: None,
                    ty: self.tensor_ty,
                    mutable: false,
                    span,
                },
            ],
            temps: vec![MirTemp {
                id: out_temp,
                ty: self.tensor_ty,
                span,
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(out_temp)),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::TensorLift(MirLiftOp::Add),
                            args: vec![
                                MirOperand::Place(MirPlace::local(left_local)),
                                MirOperand::Place(MirPlace::local(right_local)),
                            ],
                            return_ty: self.tensor_ty,
                        },
                    },
                    span,
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Temp(out_temp))),
                    span,
                },
                span,
            }],
            return_ty: self.tensor_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: Some(MirKernelShaderStage::Compute),
            span,
        }
    }

    fn source_kernel_metadata(id: MirFunctionId) -> MirDeviceFunctionMetadata {
        MirDeviceFunctionMetadata {
            identity: MirSyntheticFunctionIdentity {
                parent: id,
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

    fn host_function(
        &self,
        local_count: u32,
        temp_count: u32,
        statements: Vec<MirStatement>,
        return_operand: MirOperand,
    ) -> MirFunction {
        let span = Span::default();
        let params = vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: self.tensor_ty,
            mode: MirParamMode::Owned,
            span,
        }];
        let locals = (0..local_count)
            .map(|i| MirLocal {
                id: MirLocalId(i),
                name: None,
                ty: self.tensor_ty,
                mutable: false,
                span,
            })
            .collect();
        let temps = (0..temp_count)
            .map(|i| MirTemp {
                id: MirTempId(i),
                ty: self.tensor_ty,
                span,
            })
            .collect();
        MirFunction {
            id: HOST_FN,
            source: None,
            name: None,
            params,
            locals,
            temps,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(return_operand)),
                    span,
                },
                span,
            }],
            return_ty: self.tensor_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span,
        }
    }

    fn call_stmt(dest: MirPlace, callee: MirFunctionId, args: Vec<MirOperand>) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Call {
                destination: Some(dest),
                callee: MirCallee::Function(callee),
                args,
            },
            span: Span::default(),
        }
    }

    fn copy_stmt(&self, value_id: u32, dest: MirPlace, src: MirOperand) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Assign {
                place: dest,
                value: MirValue {
                    id: MirValueId(value_id),
                    kind: MirValueKind::Operand(src),
                    ty: self.tensor_ty,
                    span: Span::default(),
                },
            },
            span: Span::default(),
        }
    }

    fn build_program(
        &self,
        kernels: Vec<MirFunction>,
        host: MirFunction,
    ) -> (MirProgram, MirDeviceFunctionMetadataMap) {
        let mut metadata = MirDeviceFunctionMetadataMap::default();
        for kernel in &kernels {
            metadata.insert(kernel.id, Self::source_kernel_metadata(kernel.id));
        }
        let mut functions = kernels;
        functions.push(host);
        let program = MirProgram {
            functions,
            ..MirProgram::default()
        };
        (program, metadata)
    }

    fn assert_valid_and_defined(&self, program: &MirProgram) {
        let ctx = MirValidationContext::new(&self.types);
        validate_program(program, &ctx)
            .unwrap_or_else(|errors| panic!("MIR validation failed: {errors:?}"));

        let host = program
            .functions
            .iter()
            .find(|f| f.id == HOST_FN)
            .expect("host function exists");
        assert_all_host_reads_have_reaching_def(host);
    }
}

/// Walk the single-block host function in order and assert every operand read
/// by a statement or terminator has a reaching definition (parameter or prior write).
fn assert_all_host_reads_have_reaching_def(host: &MirFunction) {
    assert_eq!(host.blocks.len(), 1, "test host has one block");
    let mut defined: BTreeSet<StorageKey> = host
        .params
        .iter()
        .map(|param| StorageKey::Local(param.local))
        .collect();

    let check_operand = |operand: &MirOperand, defined: &BTreeSet<StorageKey>, context: &str| {
        let key = match operand {
            MirOperand::Place(place) => StorageKey::of_place(place),
            MirOperand::Temp(temp) => Some(StorageKey::Temp(*temp)),
            MirOperand::Constant(_) | MirOperand::Value(_) => None,
        };
        if let Some(key) = key {
            assert!(
                defined.contains(&key),
                "operand {key:?} read in {context} has no reaching definition (defined: {defined:?})"
            );
        }
    };

    let block = &host.blocks[0];
    for (index, stmt) in block.statements.iter().enumerate() {
        match &stmt.kind {
            MirStatementKind::Call {
                destination, args, ..
            } => {
                for arg in args {
                    check_operand(arg, &defined, &format!("statement {index} call arg"));
                }
                if let Some(place) = destination
                    && let Some(key) = StorageKey::of_place(place)
                {
                    defined.insert(key);
                }
            }
            MirStatementKind::Assign { place, value } => {
                if let MirValueKind::Operand(operand) = &value.kind {
                    check_operand(operand, &defined, &format!("statement {index} assign rhs"));
                }
                if let Some(key) = StorageKey::of_place(place) {
                    defined.insert(key);
                }
            }
            other => panic!("unexpected host statement in test: {other:?}"),
        }
    }
    if let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind {
        check_operand(operand, &defined, "return terminator");
    }
}

fn synthetic_closures<'a>(
    program: &'a MirProgram,
    metadata: &MirDeviceFunctionMetadataMap,
) -> Vec<&'a MirFunction> {
    program
        .functions
        .iter()
        .filter(|function| {
            metadata
                .get(&function.id)
                .is_some_and(|row| row.origin == MirFunctionOrigin::SyntheticKernelClosure)
        })
        .collect()
}

#[test]
fn diamond_reread_refuses_full_chain_and_preserves_valid_suffix_fusion() {
    // Test both argument orders in the third link:
    //   a = A(x); b = B(a); c = C(b, a); return c
    //   a = A(x); b = B(a); c = C(a, b); return c
    for consumed_first in [true, false] {
        let fx = TestFixture::new();
        let x = MirOperand::Place(MirPlace::local(MirLocalId(0)));
        let a = MirPlace::temp(MirTempId(0));
        let b = MirPlace::temp(MirTempId(1));
        let c = MirPlace::temp(MirTempId(2));
        let c_args = if consumed_first {
            vec![
                MirOperand::Temp(MirTempId(1)),
                MirOperand::Temp(MirTempId(0)),
            ]
        } else {
            vec![
                MirOperand::Temp(MirTempId(0)),
                MirOperand::Temp(MirTempId(1)),
            ]
        };

        let host = fx.host_function(
            1,
            3,
            vec![
                TestFixture::call_stmt(a.clone(), KERNEL_A, vec![x]),
                TestFixture::call_stmt(b.clone(), KERNEL_B, vec![MirOperand::Temp(MirTempId(0))]),
                TestFixture::call_stmt(c.clone(), KERNEL_C, c_args),
            ],
            MirOperand::Temp(MirTempId(2)),
        );

        let (mut program, mut metadata) = fx.build_program(
            vec![
                fx.unary_kernel(KERNEL_A),
                fx.unary_kernel(KERNEL_B),
                fx.binary_kernel(KERNEL_C),
            ],
            host,
        );
        fx.assert_valid_and_defined(&program);

        let fused = fuse_pure_device_chains(&mut program, &mut metadata, &fx.types);
        assert_eq!(
            fused, 1,
            "valid suffix [B, C] fuses while A stays unfused (consumed_first={consumed_first})"
        );
        fx.assert_valid_and_defined(&program);

        let closures = synthetic_closures(&program, &metadata);
        assert_eq!(closures.len(), 1);
        let closure = closures[0];
        assert_eq!(closure.params.len(), 1, "suffix closure takes `a` once");
        assert_eq!(
            closure.blocks[0].statements.len(),
            2,
            "suffix closure runs B then C"
        );

        let host = program.functions.iter().find(|f| f.id == HOST_FN).unwrap();
        let stmts = &host.blocks[0].statements;
        assert_eq!(
            stmts.len(),
            2,
            "host keeps `a = A(x)` and fused `c = fused_BC(a)`"
        );
        assert!(matches!(
            &stmts[0].kind,
            MirStatementKind::Call { callee: MirCallee::Function(KERNEL_A), destination: Some(dest), .. }
                if dest == &a
        ));
        assert!(matches!(
            &stmts[1].kind,
            MirStatementKind::Call { callee: MirCallee::Function(id), destination: Some(dest), args }
                if *id == closure.id && dest == &c && args == &[MirOperand::Temp(MirTempId(0))]
        ));
    }
}

#[test]
fn copy_alias_reread_of_dropped_intermediate_refuses_prefix_and_fuses_suffix() {
    // Test both rereading the binding alias `a1` and rereading the original `a`:
    //   a = A(x); a1 = a; b = B(a1); c = C(b, reread); return c
    for reread_alias in [true, false] {
        let fx = TestFixture::new();
        let x = MirOperand::Place(MirPlace::local(MirLocalId(0)));
        let a = MirPlace::temp(MirTempId(0));
        let a1 = MirPlace::local(MirLocalId(1));
        let b = MirPlace::temp(MirTempId(1));
        let c = MirPlace::temp(MirTempId(2));
        let reread = if reread_alias {
            MirOperand::Place(a1.clone())
        } else {
            MirOperand::Temp(MirTempId(0))
        };

        let host = fx.host_function(
            2,
            3,
            vec![
                TestFixture::call_stmt(a.clone(), KERNEL_A, vec![x]),
                fx.copy_stmt(0, a1.clone(), MirOperand::Temp(MirTempId(0))),
                TestFixture::call_stmt(b.clone(), KERNEL_B, vec![MirOperand::Place(a1.clone())]),
                TestFixture::call_stmt(
                    c.clone(),
                    KERNEL_C,
                    vec![MirOperand::Temp(MirTempId(1)), reread],
                ),
            ],
            MirOperand::Temp(MirTempId(2)),
        );

        let (mut program, mut metadata) = fx.build_program(
            vec![
                fx.unary_kernel(KERNEL_A),
                fx.unary_kernel(KERNEL_B),
                fx.binary_kernel(KERNEL_C),
            ],
            host,
        );
        fx.assert_valid_and_defined(&program);

        let fused = fuse_pure_device_chains(&mut program, &mut metadata, &fx.types);
        assert_eq!(
            fused, 1,
            "suffix [B, C] fuses while A and `a1 = a` stay (reread_alias={reread_alias})"
        );
        fx.assert_valid_and_defined(&program);

        let closures = synthetic_closures(&program, &metadata);
        assert_eq!(closures.len(), 1);
        let expected_params = if reread_alias { 1 } else { 2 };
        assert_eq!(closures[0].params.len(), expected_params);

        let host = program.functions.iter().find(|f| f.id == HOST_FN).unwrap();
        let stmts = &host.blocks[0].statements;
        assert_eq!(
            stmts.len(),
            3,
            "host keeps `a = A(x)`, `a1 = a`, and `c = fused_BC(...)`"
        );
        assert!(matches!(
            &stmts[0].kind,
            MirStatementKind::Call {
                callee: MirCallee::Function(KERNEL_A),
                ..
            }
        ));
        assert!(matches!(&stmts[1].kind, MirStatementKind::Assign { place, .. } if place == &a1));
        assert!(matches!(
            &stmts[2].kind,
            MirStatementKind::Call { callee: MirCallee::Function(id), destination: Some(dest), args }
                if *id == closures[0].id && dest == &c && args.len() == expected_params
        ));
    }
}

#[test]
fn pending_copy_reread_of_current_result_is_refused() {
    // a = A(x); a1 = a; b = B(a1, a); return b
    // Here `a1` is the consumed flow key and `a` is the current link's raw destination
    // (pending elimination when B extends). Neither is in `dropped` yet.
    let fx = TestFixture::new();
    let x = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    let a = MirPlace::temp(MirTempId(0));
    let a1 = MirPlace::local(MirLocalId(1));
    let b = MirPlace::temp(MirTempId(1));

    let host = fx.host_function(
        2,
        2,
        vec![
            TestFixture::call_stmt(a.clone(), KERNEL_A, vec![x]),
            fx.copy_stmt(0, a1.clone(), MirOperand::Temp(MirTempId(0))),
            TestFixture::call_stmt(
                b.clone(),
                KERNEL_B,
                vec![
                    MirOperand::Place(a1.clone()),
                    MirOperand::Temp(MirTempId(0)),
                ],
            ),
        ],
        MirOperand::Temp(MirTempId(1)),
    );

    let (mut program, mut metadata) = fx.build_program(
        vec![fx.unary_kernel(KERNEL_A), fx.binary_kernel(KERNEL_B)],
        host,
    );
    fx.assert_valid_and_defined(&program);

    let fused = fuse_pure_device_chains(&mut program, &mut metadata, &fx.types);
    assert_eq!(
        fused, 0,
        "rereading pending result `a` beside alias `a1` must refuse fusion"
    );
    fx.assert_valid_and_defined(&program);

    let host = program.functions.iter().find(|f| f.id == HOST_FN).unwrap();
    assert_eq!(host.blocks[0].statements.len(), 3);
}

#[test]
fn chained_pending_copy_reread_refuses_prefix_and_preserves_suffix() {
    // a = A(x); a1 = a; a2 = a1; b = B(a2, a1); c = C(b); return c
    // `a2` is flow_key, `a1` is an earlier pending copy of the current result.
    let fx = TestFixture::new();
    let x = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    let a = MirPlace::temp(MirTempId(0));
    let a1 = MirPlace::local(MirLocalId(1));
    let a2 = MirPlace::local(MirLocalId(2));
    let b = MirPlace::temp(MirTempId(1));
    let c = MirPlace::temp(MirTempId(2));

    let host = fx.host_function(
        3,
        3,
        vec![
            TestFixture::call_stmt(a.clone(), KERNEL_A, vec![x]),
            fx.copy_stmt(0, a1.clone(), MirOperand::Temp(MirTempId(0))),
            fx.copy_stmt(1, a2.clone(), MirOperand::Place(a1.clone())),
            TestFixture::call_stmt(
                b.clone(),
                KERNEL_B,
                vec![MirOperand::Place(a2.clone()), MirOperand::Place(a1.clone())],
            ),
            TestFixture::call_stmt(c.clone(), KERNEL_C, vec![MirOperand::Temp(MirTempId(1))]),
        ],
        MirOperand::Temp(MirTempId(2)),
    );

    let (mut program, mut metadata) = fx.build_program(
        vec![
            fx.unary_kernel(KERNEL_A),
            fx.binary_kernel(KERNEL_B),
            fx.unary_kernel(KERNEL_C),
        ],
        host,
    );
    fx.assert_valid_and_defined(&program);

    let fused = fuse_pure_device_chains(&mut program, &mut metadata, &fx.types);
    assert_eq!(
        fused, 1,
        "rereading earlier pending copy `a1` refuses A..C and fuses suffix [B, C]"
    );
    fx.assert_valid_and_defined(&program);

    let closures = synthetic_closures(&program, &metadata);
    assert_eq!(closures.len(), 1);
    assert_eq!(closures[0].params.len(), 2);

    let host = program.functions.iter().find(|f| f.id == HOST_FN).unwrap();
    let stmts = &host.blocks[0].statements;
    assert_eq!(
        stmts.len(),
        4,
        "host keeps A, a1=a, a2=a1, and fused [B, C]"
    );
    assert!(matches!(
        &stmts[3].kind,
        MirStatementKind::Call { callee: MirCallee::Function(id), destination: Some(dest), args }
            if *id == closures[0].id && dest == &c && args.len() == 2
    ));
}

#[test]
fn linear_single_use_chain_remains_fused() {
    // Both bare linear chains (`a = A(x); b = B(a); c = C(b)`) and chains with
    // a single-use binding copy (`a = A(x); a1 = a; b = B(a1); c = C(b)`) fuse.
    for with_binding_copy in [false, true] {
        let fx = TestFixture::new();
        let x = MirOperand::Place(MirPlace::local(MirLocalId(0)));
        let a = MirPlace::temp(MirTempId(0));
        let a1 = MirPlace::local(MirLocalId(1));
        let b = MirPlace::temp(MirTempId(1));
        let c = MirPlace::temp(MirTempId(2));

        let mut stmts = vec![TestFixture::call_stmt(a, KERNEL_A, vec![x.clone()])];
        let b_arg = if with_binding_copy {
            stmts.push(fx.copy_stmt(0, a1.clone(), MirOperand::Temp(MirTempId(0))));
            MirOperand::Place(a1)
        } else {
            MirOperand::Temp(MirTempId(0))
        };
        stmts.push(TestFixture::call_stmt(b, KERNEL_B, vec![b_arg]));
        stmts.push(TestFixture::call_stmt(
            c.clone(),
            KERNEL_C,
            vec![MirOperand::Temp(MirTempId(1))],
        ));

        let host = fx.host_function(2, 3, stmts, MirOperand::Temp(MirTempId(2)));

        let (mut program, mut metadata) = fx.build_program(
            vec![
                fx.unary_kernel(KERNEL_A),
                fx.unary_kernel(KERNEL_B),
                fx.unary_kernel(KERNEL_C),
            ],
            host,
        );
        fx.assert_valid_and_defined(&program);

        let fused = fuse_pure_device_chains(&mut program, &mut metadata, &fx.types);
        assert_eq!(
            fused, 1,
            "linear single-use chain fuses into one closure (with_binding_copy={with_binding_copy})"
        );
        fx.assert_valid_and_defined(&program);

        let closures = synthetic_closures(&program, &metadata);
        assert_eq!(closures.len(), 1);
        assert_eq!(closures[0].params.len(), 1);
        assert_eq!(
            closures[0].blocks[0].statements.len(),
            3,
            "closure runs A -> B -> C"
        );

        let host = program.functions.iter().find(|f| f.id == HOST_FN).unwrap();
        let host_stmts = &host.blocks[0].statements;
        assert_eq!(host_stmts.len(), 1, "host keeps only the single fused call");
        assert!(matches!(
            &host_stmts[0].kind,
            MirStatementKind::Call { callee: MirCallee::Function(id), destination: Some(dest), args }
                if *id == closures[0].id && dest == &c && args == &[x]
        ));
    }
}
