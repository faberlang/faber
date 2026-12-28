//! Small hand-built MIR lane kernels, lowered to KIR and run on the oracle.
//!
//! One block, one lane: an input tensor `b0` (any scalar element), an output
//! tensor `b1` of `i64` cells, and straight-line statements between them. The
//! lowering is the product's own (`lower_single_lane_kernel`); the oracle is
//! the reference the lowered program must agree with.
#![allow(dead_code, reason = "the shared harness serves several test binaries")]

use radix_kir::{Determinism, KernelTier, Program, ScalarType, Target};
use radix_kir_lower::lane::{LaneKernel, lower_single_lane_kernel};
use radix_kir_oracle::{Buffer, FaultKind, Memory, run};
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirInterner, MirIntrinsic, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole, MirKernelSignature,
    MirLocal, MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase,
    MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp, MirTempId,
    MirTerminator, MirTerminatorKind, MirType, MirUnOp, MirValidationContext, MirValue, MirValueId,
    MirValueKind, MirWorkgroupSize,
};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

/// How many cells the input and output tensors hold.
pub const CELLS: u64 = 8;

/// The types a test names, in one arena.
pub struct Types {
    pub table: TypeTable,
    pub interner: Interner,
    /// Lower with no interner, as a program with no names does.
    pub no_names: bool,
}

impl Types {
    pub fn new() -> Self {
        Self {
            table: TypeTable::new(),
            interner: Interner::new(),
            no_names: false,
        }
    }

    /// The bare `numerus` (an `i64`).
    pub fn int(&self) -> TypeId {
        self.table.primitive(Primitive::Int)
    }

    pub fn flag(&self) -> TypeId {
        self.table.primitive(Primitive::Bool)
    }

    pub fn sized(&mut self, width: NumericWidth) -> TypeId {
        self.table.sized_numeric(Primitive::Int, width)
    }

    pub fn wrapping(&mut self, width: NumericWidth) -> TypeId {
        self.table.intern(Type::ModularWord(width))
    }

    pub fn saturating(&mut self, width: NumericWidth) -> TypeId {
        self.table.intern(Type::SaturatingWord(width))
    }

    pub fn tensor(&mut self, element: TypeId) -> TypeId {
        let shape = self.table.intern_index(IndexExpr::Literal(CELLS));
        self.table.tensor_with_shape(element, shape)
    }
}

pub fn mir(ty: TypeId) -> MirType {
    MirType::semantic(ty)
}

pub fn int(value: i64) -> MirOperand {
    MirOperand::Constant(MirConstant::Int(value))
}

pub fn temp(id: u32) -> MirOperand {
    MirOperand::Temp(MirTempId(id))
}

pub fn local(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

/// Cell `index` of tensor parameter `param`.
pub fn cell(param: u32, index: i64) -> MirPlace {
    MirPlace {
        base: MirPlaceBase::Local(MirLocalId(param)),
        projections: vec![MirProjection::Index(int(index))],
    }
}

/// Cell `index` of tensor parameter `param`, as an operand.
pub fn cell_operand(param: u32, index: i64) -> MirOperand {
    MirOperand::Place(cell(param, index))
}

/// The input tensor's parameter local and the output tensor's.
pub const INPUT: u32 = 0;
pub const OUTPUT: u32 = 1;

/// The statements and slots of one kernel body.
pub struct Body {
    pub locals: Vec<MirLocal>,
    pub temps: Vec<MirTemp>,
    pub statements: Vec<MirStatement>,
    pub conditional: Option<(usize, usize, MirOperand)>,
    pub counted_loop: Option<(usize, usize, usize, MirOperand)>,
    next_value: u32,
}

impl Body {
    pub fn new() -> Self {
        Self {
            locals: Vec::new(),
            temps: Vec::new(),
            statements: Vec::new(),
            conditional: None,
            counted_loop: None,
            next_value: 0,
        }
    }

    /// A local of type `ty` (ids follow the two parameters).
    pub fn local(&mut self, ty: TypeId) -> u32 {
        let id = u32::try_from(self.locals.len()).unwrap() + 2;
        self.locals.push(MirLocal {
            id: MirLocalId(id),
            name: None,
            ty: mir(ty),
            mutable: true,
            span: Span::default(),
        });
        id
    }

    pub fn temp(&mut self, ty: TypeId) -> u32 {
        let id = u32::try_from(self.temps.len()).unwrap();
        self.temps.push(MirTemp {
            id: MirTempId(id),
            ty: mir(ty),
            span: Span::default(),
        });
        id
    }

    fn push(&mut self, kind: MirStatementKind) {
        self.statements.push(MirStatement {
            kind,
            span: Span::default(),
        });
    }

    fn assign(&mut self, place: MirPlace, ty: TypeId, kind: MirValueKind) {
        let id = MirValueId(self.next_value);
        self.next_value += 1;
        self.push(MirStatementKind::Assign {
            place,
            value: MirValue {
                id,
                kind,
                ty: mir(ty),
                span: Span::default(),
            },
        });
    }

    /// `place ← operand`, a plain copy.
    pub fn copy(&mut self, place: MirPlace, ty: TypeId, operand: MirOperand) {
        self.assign(place, ty, MirValueKind::Operand(operand));
    }

    /// `place ← lhs op rhs`, a value of type `ty`.
    pub fn binary(
        &mut self,
        place: MirPlace,
        ty: TypeId,
        op: MirBinOp,
        lhs: MirOperand,
        rhs: MirOperand,
    ) {
        self.assign(place, ty, MirValueKind::Binary { op, lhs, rhs });
    }

    pub fn unary(&mut self, place: MirPlace, ty: TypeId, op: MirUnOp, operand: MirOperand) {
        self.assign(place, ty, MirValueKind::Unary { op, operand });
    }

    /// `place ← operand ↦ target`, an explicit conversion the lowering sees as
    /// a runtime call.
    pub fn convert(
        &mut self,
        place: MirPlace,
        operand: MirOperand,
        source: TypeId,
        target: TypeId,
        flavor: MirConversionFlavor,
        recovery: Option<MirOperand>,
    ) {
        self.convert_at(
            place,
            operand,
            source,
            target,
            flavor,
            recovery,
            false,
            Vec::new(),
        );
    }

    /// A conversion that names a `via` hint (`Floor`, `HalfEven`, ...).
    pub fn convert_via(
        &mut self,
        place: MirPlace,
        operand: MirOperand,
        source: TypeId,
        target: TypeId,
        recovery: Option<MirOperand>,
        params: Vec<Symbol>,
    ) {
        self.convert_at(
            place,
            operand,
            source,
            target,
            MirConversionFlavor::Runtime,
            recovery,
            false,
            params,
        );
    }

    /// `place ← source.reshape(shape)`, the runtime reshape call over the
    /// result type `result`.
    pub fn reshape(
        &mut self,
        place: MirPlace,
        source: MirOperand,
        shape: MirOperand,
        result: TypeId,
    ) {
        self.push(MirStatementKind::RuntimeCall {
            destination: Some(place),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorReshape),
                args: vec![source, shape],
                return_ty: mir(result),
            },
        });
    }

    pub fn permute(&mut self, place: MirPlace, source: MirOperand, result: TypeId, axes: &[usize]) {
        self.push(MirStatementKind::RuntimeCall {
            destination: Some(place),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::TensorPermute(
                    radix_mir::MirTensorPermute::from_usizes(axes).unwrap(),
                ),
                args: vec![source],
                return_ty: mir(result),
            },
        });
    }

    /// A literal integer list temp `[values]` of array type `array`, the shape
    /// operand a reshape reads. Its `MirOperand::Temp` is the returned id.
    pub fn int_list(&mut self, array: TypeId, values: &[i64]) -> MirOperand {
        let id = u32::try_from(self.temps.len()).unwrap();
        self.temps.push(MirTemp {
            id: MirTempId(id),
            ty: mir(array),
            span: Span::default(),
        });
        self.push(MirStatementKind::Construct {
            destination: MirPlace::temp(MirTempId(id)),
            aggregate: MirAggregate {
                ty: mir(array),
                kind: MirAggregateKind::Array,
                fields: MirAggregateFields::Ordered(
                    values
                        .iter()
                        .map(|value| MirAggregateItem::Operand(int(*value)))
                        .collect(),
                ),
            },
        });
        temp(id)
    }

    pub fn round(
        &mut self,
        place: MirPlace,
        operand: MirOperand,
        result: TypeId,
        op: radix_mir::MirCollectionOp,
    ) {
        self.push(MirStatementKind::RuntimeCall {
            destination: Some(place),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(op),
                args: vec![operand],
                return_ty: mir(result),
            },
        });
    }

    /// The implicit-store form of a conversion: the language's own store node.
    pub fn store_convert(
        &mut self,
        place: MirPlace,
        operand: MirOperand,
        source: TypeId,
        target: TypeId,
    ) {
        self.convert_at(
            place,
            operand,
            source,
            target,
            MirConversionFlavor::Runtime,
            None,
            true,
            Vec::new(),
        );
    }

    fn convert_at(
        &mut self,
        place: MirPlace,
        operand: MirOperand,
        source: TypeId,
        target: TypeId,
        flavor: MirConversionFlavor,
        recovery: Option<MirOperand>,
        store: bool,
        params: Vec<Symbol>,
    ) {
        let store = store.then(|| radix_hir::HirStoreSite {
            kind: radix_hir::HirStoreKind::Assignment,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        });
        self.push(MirStatementKind::RuntimeCall {
            destination: Some(place),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store,
                    flavor,
                    source_ty: mir(source),
                    target_ty: mir(target),
                    params,
                    recovery,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![operand],
                return_ty: mir(target),
            },
        });
    }
}

/// What a run came to: the output cells and the fault, if any.
#[derive(Debug)]
pub struct Outcome {
    pub out: Vec<i64>,
    pub fault: Option<FaultKind>,
}

/// Lower `body` and run it on the oracle over `input` (cells of `input_scalar`
/// built from `input` as exact integers).
pub fn run_kernel(
    types: &mut Types,
    input_elem: TypeId,
    input_scalar: ScalarType,
    input: &[i64],
    body: Body,
) -> Outcome {
    let out_elem = types.int();
    let program = lower_kernel(types, input_elem, out_elem, body)
        .unwrap_or_else(|error| panic!("the kernel does not lower: {error:?}"));
    run_program(&program, input_scalar, input, ScalarType::I64)
}

/// Lower `body` as the product does, or say why it does not lower.
pub fn lower_kernel(
    types: &mut Types,
    input_elem: TypeId,
    out_elem: TypeId,
    body: Body,
) -> Result<Program, radix_kir_lower::LowerError> {
    let in_tensor = types.tensor(input_elem);
    lower_kernel_on(
        types,
        in_tensor,
        CELLS,
        input_elem,
        out_elem,
        body,
        &Target::cranelift(),
    )
}

/// Lower `body` for `target`, over an input parameter of type `in_tensor`
/// (its resource holds `input_count` elements, or is run-time shaped when it
/// is [`radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT`]).
pub fn lower_kernel_on(
    types: &mut Types,
    in_tensor: TypeId,
    input_count: u64,
    input_elem: TypeId,
    out_elem: TypeId,
    body: Body,
    target: &Target,
) -> Result<Program, radix_kir_lower::LowerError> {
    lower_kernel_on_tier(
        types,
        in_tensor,
        input_count,
        input_elem,
        out_elem,
        body,
        target,
        KernelTier::Default,
    )
}

pub fn lower_kernel_on_tier(
    types: &mut Types,
    in_tensor: TypeId,
    input_count: u64,
    input_elem: TypeId,
    out_elem: TypeId,
    body: Body,
    target: &Target,
    tier: KernelTier,
) -> Result<Program, radix_kir_lower::LowerError> {
    let out_tensor = types.tensor(out_elem);
    let param = |local, ty| MirParam {
        local: MirLocalId(local),
        name: None,
        ty: mir(ty),
        mode: MirParamMode::Owned,
        span: Span::default(),
    };
    let function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(INPUT, in_tensor), param(OUTPUT, out_tensor)],
        locals: body.locals.clone(),
        temps: body.temps.clone(),
        blocks: if let Some((header, loop_body, end, condition)) = &body.counted_loop {
            let block = |id, statements, kind| MirBlock {
                id: MirBlockId(id),
                statements,
                terminator: MirTerminator {
                    kind,
                    span: Span::default(),
                },
                span: Span::default(),
            };
            vec![
                block(
                    0,
                    body.statements[..*header].to_vec(),
                    MirTerminatorKind::Goto(MirBlockId(1)),
                ),
                block(
                    1,
                    body.statements[*header..*loop_body].to_vec(),
                    MirTerminatorKind::Branch {
                        condition: condition.clone(),
                        then_block: MirBlockId(2),
                        else_block: MirBlockId(3),
                    },
                ),
                block(
                    2,
                    body.statements[*loop_body..*end].to_vec(),
                    MirTerminatorKind::Goto(MirBlockId(1)),
                ),
                block(
                    3,
                    body.statements[*end..].to_vec(),
                    MirTerminatorKind::Return(None),
                ),
            ]
        } else if let Some((start, end, condition)) = &body.conditional {
            let block = |id, statements, kind| MirBlock {
                id: MirBlockId(id),
                statements,
                terminator: MirTerminator {
                    kind,
                    span: Span::default(),
                },
                span: Span::default(),
            };
            vec![
                block(
                    0,
                    body.statements[..*start].to_vec(),
                    MirTerminatorKind::Branch {
                        condition: condition.clone(),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                ),
                block(
                    1,
                    body.statements[*start..*end].to_vec(),
                    MirTerminatorKind::Goto(MirBlockId(2)),
                ),
                block(
                    2,
                    body.statements[*end..].to_vec(),
                    MirTerminatorKind::Return(None),
                ),
            ]
        } else {
            vec![MirBlock {
                id: MirBlockId(0),
                statements: body.statements.clone(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }]
        },
        return_ty: mir(types.table.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let resource = |binding, role, access, local, element: TypeId, count| MirKernelResource {
        group: 0,
        binding,
        kind: MirKernelResourceKind::StorageBuffer,
        role,
        access,
        element_ty: mir(element),
        element_count: count,
        source_local: Some(MirLocalId(local)),
        source_name: None,
        reduced_projection: None,
        class_origin: None,
    };
    let signature = MirKernelSignature {
        function: function.id,
        input: resource(
            0,
            MirKernelResourceRole::Input,
            MirKernelResourceAccess::Read,
            INPUT,
            input_elem,
            input_count,
        ),
        extra_inputs: Vec::new(),
        output: resource(
            1,
            MirKernelResourceRole::Output,
            MirKernelResourceAccess::Write,
            OUTPUT,
            out_elem,
            CELLS,
        ),
        extra_outputs: Vec::new(),
        accumulation_buffers: Vec::new(),
        builtin_inputs: Vec::new(),
        called_builtins: Vec::new(),
        workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
        dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
    };
    let mut context = MirValidationContext::new(&types.table);
    if !types.no_names {
        context.interner = MirInterner::Borrowed(&types.interner);
    }
    let recoverable: Vec<(u32, String)> = Vec::new();
    let sites = radix_mir::checked_sites(&function, &types.table);
    let slots: Vec<u32> = (0..u32::try_from(sites.len()).unwrap())
        .map(|i| 100 + i)
        .collect();
    let kernel = LaneKernel {
        name: "k",
        function: &function,
        signature: &signature,
        context: &context,
        domain: Some(0),
        rank: 1,
        nested_workgroup: None,
        functions: &[],
        recoverable: &recoverable,
        checked_slots: &slots,
    };
    lower_single_lane_kernel(&kernel, target, tier, Determinism::default())
}

/// Run a lowered kernel on the oracle over `input` (cells of `input_scalar`).
pub fn run_program(
    program: &Program,
    input_scalar: ScalarType,
    input: &[i64],
    output_scalar: ScalarType,
) -> Outcome {
    let width = |scalar: ScalarType| scalar.size_bytes() as usize;
    let mut bytes = Vec::new();
    for value in input {
        bytes.extend_from_slice(&value.to_le_bytes()[..width(input_scalar)]);
    }
    bytes.resize(width(input_scalar) * CELLS as usize, 0);
    let mut memory = Memory::new()
        .with_buffer("b0", Buffer::from_bytes(input_scalar, bytes))
        .with_buffer("b1", Buffer::zeroed(output_scalar, CELLS as usize));
    let execution = run(program, &mut memory).unwrap_or_else(|error| panic!("oracle: {error}"));
    let out = memory
        .buffer("b1")
        .unwrap()
        .bytes()
        .chunks(width(output_scalar))
        .map(|chunk| {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            i64::from_le_bytes(word)
        })
        .collect();
    Outcome {
        out,
        fault: execution.fault.map(|report| report.kind),
    }
}
