//! Already-linked MIR caller/callee lowering, with observable KIR results.
use radix_hir::DefId;
use radix_kir::{KernelTier, ScalarType, Target};
use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
use radix_kir_oracle::{Buffer, Memory, Value};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirCallee, MirConstant, MirFunction, MirFunctionId, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocal, MirLocalId, MirNamedOperand, MirOperand, MirParam, MirParamMode, MirPlace,
    MirProjection, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

const RECORD: DefId = DefId(7);

struct Fixture {
    table: TypeTable,
    interner: Interner,
    names: Vec<Symbol>,
    fields: Vec<TypeId>,
}

impl Fixture {
    fn new() -> Self {
        Self {
            table: TypeTable::new(),
            interner: Interner::new(),
            names: Vec::new(),
            fields: Vec::new(),
        }
    }

    fn numeric(&mut self, primitive: Primitive, width: NumericWidth) -> MirType {
        MirType::semantic(self.table.sized_numeric(primitive, width))
    }

    /// The record `{ x, y }` of two fields of type `field`.
    fn record(&mut self, field: MirType) -> MirType {
        self.names = vec![self.interner.intern("x"), self.interner.intern("y")];
        self.fields = vec![field.semantic_id(); 2];
        MirType::semantic(self.table.intern(Type::Struct(RECORD)))
    }

    fn context(&self) -> MirValidationContext<'_> {
        let mut context = MirValidationContext::new(&self.table);
        if !self.names.is_empty() {
            context.struct_fields.insert(
                RECORD,
                self.names
                    .iter()
                    .zip(&self.fields)
                    .map(|(name, ty)| (*name, MirType::semantic(*ty)))
                    .collect(),
            );
            context
                .struct_field_order
                .insert(RECORD, self.names.clone());
        }
        context
    }
}

fn local(id: u32) -> MirPlace {
    MirPlace::local(MirLocalId(id))
}

fn read(id: u32) -> MirOperand {
    MirOperand::Place(local(id))
}

fn field(id: u32, name: Symbol) -> MirOperand {
    MirOperand::Place(MirPlace {
        projections: vec![MirProjection::Field(name)],
        ..local(id)
    })
}

fn statement(kind: MirStatementKind) -> MirStatement {
    MirStatement {
        kind,
        span: Span::default(),
    }
}

/// A helper `f(params...) -> result` over the locals `0..params.len()` (its
/// parameters) and the further `locals` (id, type, mutable), whose one block
/// runs `statements` and returns `result`.
fn function(
    params: &[MirType],
    locals: &[(MirType, bool)],
    statements: Vec<MirStatement>,
    result: u32,
    result_ty: MirType,
) -> MirFunction {
    let local_of = |id: usize, ty: MirType, mutable: bool| MirLocal {
        id: MirLocalId(id as u32),
        name: None,
        ty,
        mutable,
        span: Span::default(),
    };
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: params
            .iter()
            .enumerate()
            .map(|(id, ty)| MirParam {
                local: MirLocalId(id as u32),
                name: None,
                ty: *ty,
                mode: MirParamMode::Owned,
                span: Span::default(),
            })
            .collect(),
        locals: params
            .iter()
            .enumerate()
            .map(|(id, ty)| local_of(id, *ty, false))
            .chain(
                locals
                    .iter()
                    .enumerate()
                    .map(|(offset, (ty, mutable))| local_of(params.len() + offset, *ty, *mutable)),
            )
            .collect(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(read(result))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: result_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

/// A signature the term seam never reads.
fn signature(ty: MirType) -> MirKernelSignature {
    let resource = |binding| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role: MirKernelResourceRole::Input,
        access: MirKernelResourceAccess::Read,
        element_ty: ty,
        element_count: 1,
        source_local: None,
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    MirKernelSignature {
        function: MirFunctionId(0),
        input: resource(0),
        extra_inputs: Vec::new(),
        output: resource(1),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    }
}

#[test]
fn lane_import_call_uses_linked_body_and_refuses_missing_or_recursive_calls() {
    let mut fixture = Fixture::new();
    let u32_ty = fixture.numeric(Primitive::Int, NumericWidth::U32);
    let nullable_ty = MirType::semantic(fixture.table.option(u32_ty.semantic_id()));
    let shape = fixture.table.intern_index(IndexExpr::Literal(1));
    let out_ty = MirType::semantic(
        fixture
            .table
            .intern(Type::Tensor(u32_ty.semantic_id(), shape)),
    );
    let unit = MirType::semantic(fixture.table.primitive(Primitive::Void));
    let invoke = |id| {
        statement(MirStatementKind::Call {
            destination: Some(local(2)),
            callee: MirCallee::Function(MirFunctionId(id)),
            args: vec![read(1)],
        })
    };
    let store = statement(MirStatementKind::Assign {
        place: MirPlace {
            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
            ..local(0)
        },
        value: MirValue {
            id: MirValueId(10),
            kind: MirValueKind::Operand(read(2)),
            ty: u32_ty,
            span: Span::default(),
        },
    });
    let mut caller = function(
        &[out_ty, u32_ty],
        &[(u32_ty, true)],
        vec![invoke(17), store],
        2,
        unit,
    );
    caller.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    let mut callee = function(&[u32_ty], &[(u32_ty, true)], vec![], 0, u32_ty);
    callee.id = MirFunctionId(17);
    let mut signature = signature(u32_ty);
    signature.input.source_local = Some(MirLocalId(1));
    signature.output.source_local = Some(MirLocalId(0));
    signature.output.role = MirKernelResourceRole::Output;
    signature.output.access = MirKernelResourceAccess::Write;
    let context = fixture.context();
    let lower = |functions: &[MirFunction]| {
        let kernel = LaneKernel {
            name: "linked_call",
            function: &caller,
            signature: &signature,
            context: &context,
            domain: Some(1),
            rank: 1,
            nested_workgroup: None,
            functions,
            recoverable: &[],
            checked_slots: &[],
        };
        lower_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
    };
    let linked = vec![callee.clone()];
    let program = lower(&linked).expect("linked scalar helper lowers");
    let mut memory = Memory::new()
        .with_scalar("b0", Value::Int(12))
        .with_buffer("b1", Buffer::zeroed(ScalarType::U32, 1));
    radix_kir_oracle::run(&program, &mut memory).expect("run linked helper");
    assert_eq!(
        memory.buffer("b1").unwrap().read(0).unwrap(),
        Value::Int(12)
    );
    assert!(lower(&[]).is_err(), "an empty table cannot inline");
    let mut unrelated = callee.clone();
    unrelated.id = MirFunctionId(18);
    assert!(
        lower(&[unrelated]).is_err(),
        "a nonempty table without the requested id cannot inline"
    );
    let mut unsupported = callee.clone();
    unsupported.return_ty = nullable_ty;
    assert!(
        lower(&[unsupported])
            .unwrap_err()
            .to_string()
            .contains("nullable helper result")
    );
    let mut asynchronous = callee.clone();
    asynchronous.is_async = true;
    assert!(
        lower(&[asynchronous])
            .unwrap_err()
            .to_string()
            .contains("asynchronous, generator or failable")
    );
    let mut failable = callee.clone();
    failable.error_ty = Some(u32_ty);
    assert!(
        lower(&[failable])
            .unwrap_err()
            .to_string()
            .contains("asynchronous, generator or failable")
    );
    callee.blocks[0].statements = vec![statement(MirStatementKind::Call {
        destination: Some(local(1)),
        callee: MirCallee::Function(MirFunctionId(17)),
        args: vec![read(0)],
    })];
    let recursive = lower(&[callee.clone()]).unwrap_err();
    assert!(recursive.to_string().contains("recursive helper calls"));
    let mut first = callee.clone();
    first.blocks[0].statements[0].kind = MirStatementKind::Call {
        destination: Some(local(1)),
        callee: MirCallee::Function(MirFunctionId(18)),
        args: vec![read(0)],
    };
    let mut second = callee.clone();
    second.id = MirFunctionId(18);
    let recursive = lower(&[first, second]).unwrap_err();
    assert!(recursive.to_string().contains("recursive helper calls"));

    let mut chain = Vec::new();
    for id in 17..25 {
        let mut function = callee.clone();
        function.id = MirFunctionId(id);
        function.blocks[0].statements = if id == 24 {
            vec![]
        } else {
            vec![statement(MirStatementKind::Call {
                destination: Some(local(1)),
                callee: MirCallee::Function(MirFunctionId(id + 1)),
                args: vec![read(0)],
            })]
        };
        chain.push(function);
    }
    let too_deep = lower(&chain).unwrap_err();
    assert!(
        too_deep
            .to_string()
            .contains("helper calls nested too deep")
    );
}

fn assert_backends(kernel: &LaneKernel<'_>) {
    let lower = |target: &Target| {
        lower_lane_kernel(
            kernel,
            target,
            KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .expect("target lowers the helper")
    };
    let metal = Target::metal();
    radix_kir::validate(&lower(&metal), &metal).expect("Metal KIR validates");
    let amdgcn = Target::amdgcn_gfx942();
    radix_kir::validate(&lower(&amdgcn), &amdgcn).expect("AMDGCN KIR validates");
    let clif = Target::cranelift();
    radix_kir_clif::kir::compile_lane_stage(&lower(&clif), &clif, 0).expect("CLIF compiles");
}

#[test]
fn lane_import_call_vector_result_is_consumed_by_caller() {
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let width = fixture.table.intern_index(IndexExpr::Literal(2));
    let vector = MirType::semantic(
        fixture
            .table
            .intern(Type::Vector(f32_ty.semantic_id(), width)),
    );
    let shape = fixture.table.intern_index(IndexExpr::Literal(1));
    let out_ty = MirType::semantic(
        fixture
            .table
            .intern(Type::Tensor(f32_ty.semantic_id(), shape)),
    );
    let unit = MirType::semantic(fixture.table.primitive(Primitive::Void));
    let construct = statement(MirStatementKind::Construct {
        destination: local(2),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Vector,
            ty: vector,
            fields: MirAggregateFields::Ordered(vec![
                MirAggregateItem::Operand(read(1)),
                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(8.0))),
            ]),
        },
    });
    let invoke = statement(MirStatementKind::Call {
        destination: Some(local(3)),
        callee: MirCallee::Function(MirFunctionId(71)),
        args: vec![read(2)],
    });
    let store = statement(MirStatementKind::Assign {
        place: MirPlace {
            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
            ..local(0)
        },
        value: MirValue {
            id: MirValueId(10),
            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                projections: vec![MirProjection::VectorLane(1)],
                ..local(3)
            })),
            ty: f32_ty,
            span: Span::default(),
        },
    });
    let mut caller = function(
        &[out_ty, f32_ty],
        &[(vector, true), (vector, true)],
        vec![construct, invoke, store],
        3,
        unit,
    );
    caller.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    let mut callee = function(&[vector], &[], vec![], 0, vector);
    callee.id = MirFunctionId(71);
    let linked = vec![callee];
    let mut signature = signature(f32_ty);
    signature.input.source_local = Some(MirLocalId(1));
    signature.output.source_local = Some(MirLocalId(0));
    signature.output.role = MirKernelResourceRole::Output;
    signature.output.access = MirKernelResourceAccess::Write;
    let context = fixture.context();
    let kernel = LaneKernel {
        name: "vector_result",
        function: &caller,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: None,
        functions: &linked,
        recoverable: &[],
        checked_slots: &[],
    };
    assert_backends(&kernel);
    let program = lower_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("vector return lowers");
    let mut memory = Memory::new()
        .with_scalar("b0", Value::F32(3.5))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1));
    radix_kir_oracle::run(&program, &mut memory).expect("run vector helper");
    assert_eq!(
        memory.buffer("b1").unwrap().read(0).unwrap(),
        Value::F32(8.0)
    );
}

#[test]
fn lane_import_call_record_result_is_consumed_by_caller() {
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let record = fixture.record(f32_ty);
    let (x, y) = (fixture.names[0], fixture.names[1]);
    let shape = fixture.table.intern_index(IndexExpr::Literal(1));
    let out_ty = MirType::semantic(
        fixture
            .table
            .intern(Type::Tensor(f32_ty.semantic_id(), shape)),
    );
    let unit = MirType::semantic(fixture.table.primitive(Primitive::Void));
    let construct = statement(MirStatementKind::Construct {
        destination: local(1),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Struct(RECORD),
            ty: record,
            fields: MirAggregateFields::Named(vec![
                MirNamedOperand {
                    name: x,
                    value: read(0),
                },
                MirNamedOperand {
                    name: y,
                    value: MirOperand::Constant(MirConstant::Float(8.0)),
                },
            ]),
        },
    });
    let mut callee = function(&[f32_ty], &[(record, false)], vec![construct], 1, record);
    callee.id = MirFunctionId(71);
    let invoke = statement(MirStatementKind::Call {
        destination: Some(local(2)),
        callee: MirCallee::Function(MirFunctionId(71)),
        args: vec![read(1)],
    });
    let read_field = statement(MirStatementKind::Call {
        destination: Some(local(3)),
        callee: MirCallee::Function(MirFunctionId(72)),
        args: vec![read(2)],
    });
    let store = statement(MirStatementKind::Assign {
        place: MirPlace {
            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
            ..local(0)
        },
        value: MirValue {
            id: MirValueId(10),
            kind: MirValueKind::Operand(read(3)),
            ty: f32_ty,
            span: Span::default(),
        },
    });
    let mut caller = function(
        &[out_ty, f32_ty],
        &[(record, true), (f32_ty, true)],
        vec![invoke, read_field, store],
        2,
        unit,
    );
    caller.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    let mut reader = function(&[record], &[], vec![], 0, f32_ty);
    reader.id = MirFunctionId(72);
    reader.blocks[0].terminator.kind = MirTerminatorKind::Return(Some(field(0, y)));
    let linked = vec![callee, reader];
    let mut signature = signature(f32_ty);
    signature.input.source_local = Some(MirLocalId(1));
    signature.output.source_local = Some(MirLocalId(0));
    signature.output.role = MirKernelResourceRole::Output;
    signature.output.access = MirKernelResourceAccess::Write;
    let mut context = fixture.context();
    context.interner = radix_mir::MirInterner::Borrowed(&fixture.interner);
    let kernel = LaneKernel {
        name: "record_result",
        function: &caller,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: None,
        functions: &linked,
        recoverable: &[],
        checked_slots: &[],
    };
    assert_backends(&kernel);
    let program = lower_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("record return lowers");
    let mut memory = Memory::new()
        .with_scalar("b0", Value::F32(3.5))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1));
    radix_kir_oracle::run(&program, &mut memory).expect("run record helper");
    assert_eq!(
        memory.buffer("b1").unwrap().read(0).unwrap(),
        Value::F32(8.0)
    );
}

#[test]
fn lane_import_call_vector_early_returns_choose_the_right_branch() {
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let flag = MirType::semantic(fixture.table.primitive(Primitive::Bool));
    let width = fixture.table.intern_index(IndexExpr::Literal(2));
    let vector = MirType::semantic(
        fixture
            .table
            .intern(Type::Vector(f32_ty.semantic_id(), width)),
    );
    let shape = fixture.table.intern_index(IndexExpr::Literal(1));
    let out_ty = MirType::semantic(
        fixture
            .table
            .intern(Type::Tensor(f32_ty.semantic_id(), shape)),
    );
    let unit = MirType::semantic(fixture.table.primitive(Primitive::Void));
    let construct = |dst, x, y| {
        statement(MirStatementKind::Construct {
            destination: local(dst),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Vector,
                ty: vector,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(x))),
                    MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Float(y))),
                ]),
            },
        })
    };
    let mut callee = function(
        &[flag],
        &[(vector, false), (vector, false)],
        vec![construct(1, 1.0, 2.0), construct(2, 5.0, 7.0)],
        1,
        vector,
    );
    callee.id = MirFunctionId(81);
    callee.blocks[0].terminator.kind = MirTerminatorKind::Branch {
        condition: read(0),
        then_block: MirBlockId(1),
        else_block: MirBlockId(2),
    };
    for (id, result) in [(1, 1), (2, 2)] {
        callee.blocks.push(MirBlock {
            id: MirBlockId(id),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(read(result))),
                span: Span::default(),
            },
            span: Span::default(),
        });
    }
    let linked = vec![callee];
    let mut signature = signature(f32_ty);
    signature.input.source_local = Some(MirLocalId(1));
    signature.output.source_local = Some(MirLocalId(0));
    signature.output.role = MirKernelResourceRole::Output;
    signature.output.access = MirKernelResourceAccess::Write;
    let context = fixture.context();
    for (choice, expected) in [(true, 2.0), (false, 7.0)] {
        let invoke = statement(MirStatementKind::Call {
            destination: Some(local(2)),
            callee: MirCallee::Function(MirFunctionId(81)),
            args: vec![MirOperand::Constant(MirConstant::Bool(choice))],
        });
        let store = statement(MirStatementKind::Assign {
            place: MirPlace {
                projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                    MirConstant::Int(0),
                ))],
                ..local(0)
            },
            value: MirValue {
                id: MirValueId(10),
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                    projections: vec![MirProjection::VectorLane(1)],
                    ..local(2)
                })),
                ty: f32_ty,
                span: Span::default(),
            },
        });
        let mut caller = function(
            &[out_ty, f32_ty],
            &[(vector, true)],
            vec![invoke, store],
            2,
            unit,
        );
        caller.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
        let kernel = LaneKernel {
            name: "early_return",
            function: &caller,
            signature: &signature,
            context: &context,
            domain: Some(1),
            rank: 1,
            nested_workgroup: None,
            functions: &linked,
            recoverable: &[],
            checked_slots: &[],
        };
        let program = lower_lane_kernel(
            &kernel,
            &Target::cranelift(),
            KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .expect("branching helper lowers");
        let mut memory = Memory::new()
            .with_scalar("b0", Value::F32(0.0))
            .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1));
        radix_kir_oracle::run(&program, &mut memory).expect("branching helper runs");
        assert_eq!(
            memory.buffer("b1").unwrap().read(0).unwrap(),
            Value::F32(expected)
        );
    }
}

#[test]
fn lane_import_call_record_vector_field_lane_is_consumed() {
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let width = fixture.table.intern_index(IndexExpr::Literal(2));
    let vector = MirType::semantic(
        fixture
            .table
            .intern(Type::Vector(f32_ty.semantic_id(), width)),
    );
    let record = fixture.record(vector);
    let (x, y) = (fixture.names[0], fixture.names[1]);
    let shape = fixture.table.intern_index(IndexExpr::Literal(1));
    let out_ty = MirType::semantic(
        fixture
            .table
            .intern(Type::Tensor(f32_ty.semantic_id(), shape)),
    );
    let unit = MirType::semantic(fixture.table.primitive(Primitive::Void));
    let make_vector = |dst, a, b| {
        statement(MirStatementKind::Construct {
            destination: local(dst),
            aggregate: MirAggregate {
                kind: MirAggregateKind::Vector,
                ty: vector,
                fields: MirAggregateFields::Ordered(vec![
                    MirAggregateItem::Operand(float_operand(a)),
                    MirAggregateItem::Operand(float_operand(b)),
                ]),
            },
        })
    };
    let make_record = statement(MirStatementKind::Construct {
        destination: local(2),
        aggregate: MirAggregate {
            kind: MirAggregateKind::Struct(RECORD),
            ty: record,
            fields: MirAggregateFields::Named(vec![
                MirNamedOperand {
                    name: x,
                    value: read(0),
                },
                MirNamedOperand {
                    name: y,
                    value: read(1),
                },
            ]),
        },
    });
    let mut callee = function(
        &[],
        &[(vector, false), (vector, false), (record, false)],
        vec![
            make_vector(0, 1.0, 2.0),
            make_vector(1, 5.0, 7.0),
            make_record,
        ],
        2,
        record,
    );
    callee.id = MirFunctionId(91);
    let invoke = statement(MirStatementKind::Call {
        destination: Some(local(2)),
        callee: MirCallee::Function(MirFunctionId(91)),
        args: vec![],
    });
    let store = statement(MirStatementKind::Assign {
        place: MirPlace {
            projections: vec![MirProjection::ProvenIndex(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
            ..local(0)
        },
        value: MirValue {
            id: MirValueId(10),
            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                projections: vec![MirProjection::Field(y), MirProjection::VectorLane(1)],
                ..local(2)
            })),
            ty: f32_ty,
            span: Span::default(),
        },
    });
    let mut caller = function(
        &[out_ty, f32_ty],
        &[(record, true)],
        vec![invoke, store],
        2,
        unit,
    );
    caller.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    let linked = vec![callee];
    let mut signature = signature(f32_ty);
    signature.input.source_local = Some(MirLocalId(1));
    signature.output.source_local = Some(MirLocalId(0));
    signature.output.role = MirKernelResourceRole::Output;
    signature.output.access = MirKernelResourceAccess::Write;
    let mut context = fixture.context();
    context.interner = radix_mir::MirInterner::Borrowed(&fixture.interner);
    let kernel = LaneKernel {
        name: "record_vector_result",
        function: &caller,
        signature: &signature,
        context: &context,
        domain: Some(1),
        rank: 1,
        nested_workgroup: None,
        functions: &linked,
        recoverable: &[],
        checked_slots: &[],
    };
    let program = lower_lane_kernel(
        &kernel,
        &Target::cranelift(),
        KernelTier::Default,
        radix_kir::Determinism::Bounded,
    )
    .expect("record vector return lowers");
    let mut memory = Memory::new()
        .with_scalar("b0", Value::F32(0.0))
        .with_buffer("b1", Buffer::zeroed(ScalarType::F32, 1));
    radix_kir_oracle::run(&program, &mut memory).expect("record vector helper runs");
    assert_eq!(
        memory.buffer("b1").unwrap().read(0).unwrap(),
        Value::F32(7.0)
    );
}

fn float_operand(value: f64) -> MirOperand {
    MirOperand::Constant(MirConstant::Float(value))
}

#[path = "lane_import_call/bit_helper_test.rs"]
mod bit_helper_test;
