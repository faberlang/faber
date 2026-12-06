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

fn loop_bound_program(mode: u8) -> radix_kir::Program {
    let mut types = TypeTable::new();
    let int = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let span = Span::default();
    let shape = types.intern_index(radix_types::IndexExpr::Literal(128));
    let tensor =
        MirType::semantic(types.intern(radix_types::Type::Tensor(int.semantic_id(), shape)));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let local = |id| MirPlace::local(MirLocalId(id));
    let read = |id| MirOperand::Place(local(id));
    let assign = |id, op, lhs, rhs, ty| MirStatement {
        kind: MirStatementKind::Assign {
            place: local(id),
            value: MirValue {
                id: MirValueId(id),
                kind: MirValueKind::Binary { op, lhs, rhs },
                ty,
                span,
            },
        },
        span,
    };
    let block = |id, statements, kind| MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator { kind, span },
        span,
    };
    let mut function = branch_or_throw(int, boolean, int, radix_lexer::Symbol(0));
    function.params = vec![
        MirParam {
            local: MirLocalId(1),
            name: None,
            ty: tensor,
            mode: MirParamMode::MutRef,
            span,
        },
        MirParam {
            local: MirLocalId(5),
            name: None,
            ty: int,
            mode: MirParamMode::Owned,
            span,
        },
    ];
    function.return_ty = void;
    function.locals = (2..=7)
        .filter(|id| *id != 5)
        .map(|id| MirLocal {
            id: MirLocalId(id),
            name: None,
            ty: if id == 4 { boolean } else { int },
            mutable: id == 3,
            span,
        })
        .collect();
    function.error_ty = None;
    let divisor = match mode {
        1 => vec![assign(
            6,
            MirBinOp::Sub,
            read(0),
            MirOperand::Constant(MirConstant::Int(1)),
            int,
        )],
        2 => vec![assign(
            6,
            MirBinOp::Add,
            read(3),
            MirOperand::Constant(MirConstant::Int(1)),
            int,
        )],
        3 => vec![
            assign(6, MirBinOp::Sub, read(5), read(5), int),
            assign(
                7,
                MirBinOp::Add,
                read(6),
                MirOperand::Constant(MirConstant::Int(i64::MIN)),
                int,
            ),
        ],
        _ => vec![],
    };
    let division = assign(
        2,
        if mode == 4 {
            MirBinOp::Add
        } else {
            MirBinOp::Div
        },
        if mode == 3 { read(7) } else { read(0) },
        match mode {
            0 | 4 => MirOperand::Constant(MirConstant::Int(3)),
            3 => MirOperand::Constant(MirConstant::Int(-1)),
            _ => read(6),
        },
        int,
    );
    let mut entry = vec![assign(3, MirBinOp::Sub, read(5), read(5), int)];
    let mut header = vec![];
    if mode == 2 {
        header.extend(divisor);
        header.push(division);
    } else {
        entry.extend(divisor);
        entry.push(division);
    }
    header.push(assign(4, MirBinOp::Lt, read(3), read(2), boolean));
    function.blocks = vec![
        block(0, entry, MirTerminatorKind::Goto(MirBlockId(1))),
        block(
            1,
            header,
            MirTerminatorKind::Branch {
                condition: read(4),
                then_block: MirBlockId(2),
                else_block: MirBlockId(3),
            },
        ),
        block(
            2,
            vec![assign(
                3,
                MirBinOp::Add,
                read(3),
                MirOperand::Constant(MirConstant::Int(1)),
                int,
            )],
            MirTerminatorKind::Goto(MirBlockId(1)),
        ),
        block(
            3,
            vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace {
                        base: radix_mir::MirPlaceBase::Local(MirLocalId(1)),
                        projections: vec![radix_mir::MirProjection::ProvenIndex(read(0))],
                    },
                    value: MirValue {
                        id: MirValueId(6),
                        kind: MirValueKind::Operand(read(3)),
                        ty: int,
                        span,
                    },
                },
                span,
            }],
            MirTerminatorKind::Return(None),
        ),
    ];
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            int,
            Some(MirLocalId(5)),
        ),
        extra_inputs: vec![],
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            int,
            Some(MirLocalId(1)),
        ),
        extra_outputs: vec![],
        accumulation_buffers: vec![],
        builtin_inputs: vec![radix_mir::MirKernelBuiltinInput {
            local: MirLocalId(0),
            source_name: None,
            builtin: radix_mir::MirKernelBuiltin::GlobalInvocationX,
            ty: int,
        }],
        called_builtins: vec![],
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 128, y: 1, z: 1 },
    };
    let context = MirValidationContext::new(&types);
    let kernel = LaneKernel {
        name: "loop_bound",
        function: &function,
        signature: &signature,
        context: &context,
        domain: 1,
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    lower_lane_kernel(
        &kernel,
        &Target::metal(),
        KernelTier::Default,
        Determinism::Bounded,
    )
    .unwrap()
}

#[test]
fn preloop_division_bound_stays_outside_loop() {
    let program = loop_bound_program(0);
    let body = &program.stages[0].kernel().unwrap().body;
    let loop_body = body
        .iter()
        .find_map(|s| {
            if let Stmt::Loop { body } = s {
                Some(body)
            } else {
                None
            }
        })
        .unwrap();
    assert!(!format!("{loop_body:?}").contains("Arith(Div"), "{body:#?}");
    assert!(format!("{body:?}").contains("Arith(Div"), "{body:#?}");
    let mut memory = radix_kir_oracle::Memory::new()
        .with_scalar("b0", radix_kir_oracle::Value::Int(7))
        .with_buffer(
            "b1",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::I64, 128),
        )
        .with_extent("b1", 0, 128);
    let run = radix_kir_oracle::run(&program, &mut memory).unwrap();
    assert_eq!(run.fault, None);
    for lane in 0..64 {
        assert_eq!(
            memory.buffer("b1").unwrap().read(lane).unwrap(),
            radix_kir_oracle::Value::Int(lane as i128 / 3)
        );
    }
}

#[test]
fn faulting_preloop_bound_and_mutating_header_remain_ordered() {
    let faulting = loop_bound_program(1);
    let body = &faulting.stages[0].kernel().unwrap().body;
    let index = body
        .iter()
        .position(|s| matches!(s, Stmt::Loop { .. }))
        .unwrap();
    assert!(
        has_statement(&body[..index], &|s| matches!(s, Stmt::Fault(_))),
        "{body:#?}"
    );
    assert!(
        !format!("{:?}", &body[index..]).contains("Arith(Div"),
        "{body:#?}"
    );
    use radix_kir::printer::Printer;
    let printed = radix_kir_msl::kir::MetalPrinter
        .print(&faulting, &Target::metal())
        .unwrap();
    let source = printed.artifact.text().unwrap();
    let source = &source[source.find("kernel void").unwrap()..];
    let loop_pos = source.find("while (true)").unwrap();
    assert!(source[..loop_pos].contains("kir_floor_div("), "{source}");
    assert!(!source[loop_pos..].contains("kir_floor_div("), "{source}");
    let mut memory = radix_kir_oracle::Memory::new()
        .with_scalar("b0", radix_kir_oracle::Value::Int(7))
        .with_buffer(
            "b1",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::I64, 128),
        )
        .with_extent("b1", 0, 128);
    assert!(
        radix_kir_oracle::run(&faulting, &mut memory)
            .unwrap()
            .fault
            .is_some()
    );
    let overflow = loop_bound_program(3);
    let mut memory = radix_kir_oracle::Memory::new()
        .with_scalar("b0", radix_kir_oracle::Value::Int(7))
        .with_buffer(
            "b1",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::I64, 128),
        )
        .with_extent("b1", 0, 128);
    assert!(
        radix_kir_oracle::run(&overflow, &mut memory)
            .unwrap()
            .fault
            .is_some()
    );

    let changing = loop_bound_program(2);
    let body = &changing.stages[0].kernel().unwrap().body;
    let loop_body = body
        .iter()
        .find_map(|s| {
            if let Stmt::Loop { body } = s {
                Some(body)
            } else {
                None
            }
        })
        .unwrap();
    assert!(format!("{loop_body:?}").contains("Arith(Div"), "{body:#?}");
    let mut memory = radix_kir_oracle::Memory::new()
        .with_scalar("b0", radix_kir_oracle::Value::Int(7))
        .with_buffer(
            "b1",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::I64, 128),
        )
        .with_extent("b1", 0, 128);
    assert!(
        radix_kir_oracle::run(&changing, &mut memory)
            .unwrap()
            .fault
            .is_none()
    );
    for lane in 0..64 {
        let mut count = 0;
        while count < lane / (count + 1) {
            count += 1;
        }
        assert_eq!(
            memory.buffer("b1").unwrap().read(lane as i128).unwrap(),
            radix_kir_oracle::Value::Int(count as i128)
        );
    }
}

#[test]
fn preloop_sum_bound_stays_outside_loop() {
    let program = loop_bound_program(4);
    let body = &program.stages[0].kernel().unwrap().body;
    let loop_body = body
        .iter()
        .find_map(|s| match s {
            Stmt::Loop { body } => Some(body),
            _ => None,
        })
        .unwrap();
    let header: Vec<_> = loop_body
        .iter()
        .take_while(|s| !matches!(s, Stmt::If { .. }))
        .collect();
    assert!(!format!("{header:?}").contains("Arith(Add"), "{body:#?}");
    let mut memory = radix_kir_oracle::Memory::new()
        .with_scalar("b0", radix_kir_oracle::Value::Int(7))
        .with_buffer(
            "b1",
            radix_kir_oracle::Buffer::zeroed(radix_kir::ScalarType::I64, 128),
        )
        .with_extent("b1", 0, 128);
    assert!(
        radix_kir_oracle::run(&program, &mut memory)
            .unwrap()
            .fault
            .is_none()
    );
    for lane in 0..64 {
        assert_eq!(
            memory.buffer("b1").unwrap().read(lane).unwrap(),
            radix_kir_oracle::Value::Int(lane + 3)
        );
    }
}
