//! LLVM acceptance for linked lane helpers and record tensor reads.
use radix_hir::DefId;
use radix_kir::KernelTier;
use radix_kir_lower::lane::{LaneKernel, lower_lane_kernel};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateKind, MirBlock, MirBlockId, MirCallee,
    MirConstant, MirFunction, MirFunctionId, MirKernelDispatchSize, MirKernelResource,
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
fn linked_record_helper_prints_on_llvm() {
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
        domain: 1,
        rank: 1,
        nested_workgroup: None,
        functions: &linked,
        recoverable: &[],
        checked_slots: &[],
    };
    for (printer, target, _) in crate::llvm_targets() {
        let program = lower_lane_kernel(
            &kernel,
            &target,
            KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .expect("linked record helper lowers");
        crate::print_llvm(&printer, &program, &target);
    }
}

/// Record tensor field reads lower to packed byte loads, not ordinary scalar loads.
#[test]
fn record_tensor_field_prints_on_llvm() {
    let mut fixture = Fixture::new();
    let f32_ty = fixture.numeric(Primitive::Float, NumericWidth::F32);
    let record = fixture.record(f32_ty);
    let shape = fixture.table.intern_index(IndexExpr::Literal(2));
    let input = MirType::semantic(
        fixture
            .table
            .intern(Type::Tensor(record.semantic_id(), shape)),
    );
    let output = MirType::semantic(
        fixture
            .table
            .intern(Type::Tensor(f32_ty.semantic_id(), shape)),
    );
    let unit = MirType::semantic(fixture.table.primitive(Primitive::Void));
    let index = || MirProjection::Index(MirOperand::Constant(MirConstant::Int(1)));
    let store = statement(MirStatementKind::Assign {
        place: MirPlace {
            projections: vec![index()],
            ..local(1)
        },
        value: MirValue {
            id: MirValueId(0),
            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                projections: vec![index(), MirProjection::Field(fixture.names[1])],
                ..local(0)
            })),
            ty: f32_ty,
            span: Span::default(),
        },
    });
    let mut caller = function(&[input, output], &[], vec![store], 0, unit);
    caller.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    let mut signature = signature(record);
    signature.input.source_local = Some(MirLocalId(0));
    signature.input.element_count = 2;
    signature.output.source_local = Some(MirLocalId(1));
    signature.output.element_ty = f32_ty;
    signature.output.element_count = 2;
    signature.output.role = MirKernelResourceRole::Output;
    signature.output.access = MirKernelResourceAccess::Write;
    let mut context = fixture.context();
    context.interner = radix_mir::MirInterner::Borrowed(&fixture.interner);
    let kernel = LaneKernel {
        name: "record_tensor",
        function: &caller,
        signature: &signature,
        context: &context,
        domain: 0,
        rank: 0,
        nested_workgroup: None,
        functions: &[],
        recoverable: &[],
        checked_slots: &[],
    };
    for (printer, target, _) in crate::llvm_targets() {
        let program = radix_kir_lower::lane::lower_single_lane_kernel(
            &kernel,
            &target,
            KernelTier::Default,
            radix_kir::Determinism::Bounded,
        )
        .expect("record tensor lowers");
        let printed = crate::print_llvm(&printer, &program, &target);
        assert!(printed.artifact.text().unwrap().contains("load i8"));
    }
}
