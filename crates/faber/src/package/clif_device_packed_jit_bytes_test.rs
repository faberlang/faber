use std::cell::RefCell;

use radix::module::lexer::{Interner, Span, Symbol};
use radix_mir::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBinOp, MirBlock,
    MirBlockId, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirFunction,
    MirFunctionId, MirInterner, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirProgram, MirProjection, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTerminator, MirTerminatorKind, MirValidationContext, MirValue, MirValueId, MirValueKind,
    ValidatedMir,
};
use radix_mir_interpreter::{RunnerError, run_entry_with_stats};
use radix_mir_values::BufferHost;
use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};

use super::*;

#[path = "clif_device_packed_views_test.rs"]
mod packed_views;

/// Which byte order a conversion's `via le|be` param selects.
#[derive(Clone, Copy)]
enum Endian {
    /// Little-endian words.
    Le,
    /// Big-endian words.
    Be,
}

/// One export/import leg over a single byte order.
struct BytesLeg {
    /// The leg's `via` byte order.
    endian: Endian,
    /// The reference codec's expected byte image of the export, read byte by byte.
    image: Vec<u8>,
    /// Cells read from the re-imported tensor: coordinates and the widened value.
    reads: Vec<(Vec<i64>, i64)>,
    /// Linear ordinal reads of the re-imported tensor: ordinal and widened value.
    ordinals: Vec<(i64, i64)>,
}

/// A wrong-count import whose eager recovery must select the constructed tensor.
struct MismatchLeg {
    /// Extents of a smaller packed tensor whose export supplies too few bytes.
    short_dims: Vec<i64>,
    /// The byte order both of the leg's conversions use.
    endian: Endian,
    /// Cells read from the recovered tensor: coordinates and the widened value.
    reads: Vec<(Vec<i64>, i64)>,
}

/// One validated packed byte-image entry: the MIR the fixture builds and what every
/// engine must show.
struct PackedBytesCase {
    /// Case name for failure messages.
    name: &'static str,
    /// Packed element width in bits and its signedness.
    bits: u8,
    signed: bool,
    /// Tensor extents; packed storage keeps at least one axis.
    dims: Vec<i64>,
    /// Coordinate writes before export: coordinates and the value stored.
    writes: Vec<(Vec<i64>, i64)>,
    /// One export/import leg per byte order.
    legs: Vec<BytesLeg>,
    /// The wrong-count import with eager recovery, when present.
    mismatch: Option<MismatchLeg>,
}

/// The entry's statement builder: fresh locals and values, the emitted statements, and
/// the aggregate assertion result. Free methods over the shared state; closures would
/// fight the interleaved borrows.
struct EntryBuilder {
    locals: Vec<MirLocal>,
    statements: Vec<MirStatement>,
    values: u32,
    next_local: u32,
    all: Option<MirLocalId>,
}

impl EntryBuilder {
    /// Allocate one fresh local of `ty`.
    fn fresh_local(&mut self, ty: radix_mir::MirType, span: Span) -> MirLocalId {
        let id = MirLocalId(self.next_local);
        self.next_local += 1;
        self.locals.push(MirLocal {
            id,
            name: None,
            ty,
            mutable: false,
            span,
        });
        id
    }

    /// Build one constant integer list in a fresh local.
    fn constant_list(
        &mut self,
        cells: &[i64],
        list_ty: radix_mir::MirType,
        span: Span,
    ) -> MirLocalId {
        let id = self.fresh_local(list_ty, span);
        self.statements.push(MirStatement {
            kind: MirStatementKind::Construct {
                destination: MirPlace::local(id),
                aggregate: MirAggregate {
                    kind: MirAggregateKind::Array,
                    ty: list_ty,
                    fields: MirAggregateFields::Ordered(
                        cells
                            .iter()
                            .map(|cell| {
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    *cell,
                                )))
                            })
                            .collect(),
                    ),
                },
            },
            span,
        });
        id
    }

    /// Assign one value of `kind` to the destination local.
    fn assign_value(
        &mut self,
        destination: MirLocalId,
        kind: MirValueKind,
        ty: radix_mir::MirType,
        span: Span,
    ) {
        let id = MirValueId(self.values);
        self.values += 1;
        self.statements.push(MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(destination),
                value: MirValue { id, kind, ty, span },
            },
            span,
        });
    }

    /// Push one runtime call statement.
    fn runtime_call(
        &mut self,
        destination: Option<MirLocalId>,
        intrinsic: MirIntrinsic,
        args: Vec<MirOperand>,
        return_ty: radix_mir::MirType,
        span: Span,
    ) {
        self.statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: destination.map(MirPlace::local),
                call: MirRuntimeCall {
                    intrinsic,
                    args,
                    return_ty,
                },
            },
            span,
        });
    }

    /// Push one runtime `Convert` call of `argument` into `destination`.
    fn convert_call(
        &mut self,
        destination: MirLocalId,
        conversion: MirConversion,
        argument: MirLocalId,
        return_ty: radix_mir::MirType,
        span: Span,
    ) {
        let args = vec![MirOperand::Place(MirPlace::local(argument))];
        self.runtime_call(
            Some(destination),
            MirIntrinsic::Convert(conversion),
            args,
            return_ty,
            span,
        );
    }

    /// Assert `lhs == rhs`, conjoining the boolean into the entry's aggregate result.
    fn equal(&mut self, lhs: MirOperand, rhs: i64, boolean: radix_mir::MirType, span: Span) {
        let equals = self.fresh_local(boolean, span);
        self.assign_value(
            equals,
            MirValueKind::Binary {
                op: MirBinOp::Eq,
                lhs,
                rhs: MirOperand::Constant(MirConstant::Int(rhs)),
            },
            boolean,
            span,
        );
        self.all = Some(match self.all {
            Some(previous) => {
                let both = self.fresh_local(boolean, span);
                self.assign_value(
                    both,
                    MirValueKind::Binary {
                        op: MirBinOp::And,
                        lhs: MirOperand::Place(MirPlace::local(previous)),
                        rhs: MirOperand::Place(MirPlace::local(equals)),
                    },
                    boolean,
                    span,
                );
                both
            }
            None => equals,
        });
    }

    /// Read one indexed cell of `base` into a fresh local of `ty`.
    fn read_at(
        &mut self,
        base: MirLocalId,
        ordinal: i64,
        ty: radix_mir::MirType,
        span: Span,
    ) -> MirLocalId {
        let read = self.fresh_local(ty, span);
        self.assign_value(
            read,
            MirValueKind::Operand(MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(base),
                projections: vec![MirProjection::Index(MirOperand::Constant(
                    MirConstant::Int(ordinal),
                ))],
            })),
            ty,
            span,
        );
        read
    }

    /// Assemble the finished function: the built block branches on the aggregate
    /// assertion and the two result blocks return the status codes.
    fn finish(self, number: radix_mir::MirType, span: Span) -> MirProgram {
        let terminator = MirTerminator {
            kind: MirTerminatorKind::Branch {
                condition: self
                    .all
                    .map_or(MirOperand::Constant(MirConstant::Bool(true)), |local| {
                        MirOperand::Place(MirPlace::local(local))
                    }),
                then_block: MirBlockId(1),
                else_block: MirBlockId(2),
            },
            span,
        };
        let result_block = |id, result| MirBlock {
            id: MirBlockId(id),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(
                    result,
                )))),
                span,
            },
            span,
        };
        let Self {
            locals,
            statements,
            all: _,
            values: _,
            next_local: _,
        } = self;
        MirProgram {
            functions: vec![MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals,
                temps: vec![],
                blocks: vec![
                    MirBlock {
                        id: MirBlockId(0),
                        statements,
                        terminator,
                        span,
                    },
                    result_block(1, 0),
                    result_block(2, 1),
                ],
                return_ty: number,
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            }],
        }
    }
}

/// Intern one tensor type with literal dimensions `dims`.
fn tensor_type(types: &mut TypeTable, element: TypeId, dims: &[i64]) -> radix_mir::MirType {
    let axes = dims
        .iter()
        .map(|dim| types.intern_index(IndexExpr::Literal(u64::try_from(*dim).expect("extent"))))
        .collect::<Vec<_>>();
    let shape = types.intern_index(IndexExpr::Tuple(axes));
    radix_mir::MirType::semantic(types.intern(Type::Tensor(element, shape)))
}

/// The shared MIR skeleton every entry needs: element, list, and tensor types plus the
/// `numerus` return type and the boolean assertion type.
struct CaseTypes {
    element: TypeId,
    element_ty: radix_mir::MirType,
    tensor_ty: radix_mir::MirType,
    bytes_list_ty: radix_mir::MirType,
    int_list_ty: radix_mir::MirType,
    byte_ty: radix_mir::MirType,
    word_ty: radix_mir::MirType,
    boolean: radix_mir::MirType,
    vacuum: radix_mir::MirType,
    number: radix_mir::MirType,
}

/// Intern the case's element, byte, list, boolean, vacuum, number, and tensor types.
fn case_types(types: &mut TypeTable, bits: u8, signed: bool, dims: &[i64]) -> CaseTypes {
    let width = if signed {
        NumericWidth::SignedBits(u16::from(bits))
    } else {
        NumericWidth::UnsignedBits(u16::from(bits))
    };
    let element = types.sized_numeric(Primitive::Int, width);
    let integer = types.primitive(Primitive::Int);
    let boolean = radix_mir::MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = radix_mir::MirType::semantic(types.primitive(Primitive::Void));
    let number = radix_mir::MirType::semantic(integer);
    let byte = types.bits(BitsWidth::B8);
    let byte_ty = radix_mir::MirType::semantic(byte);
    let word_ty = radix_mir::MirType::semantic(types.bits(BitsWidth::B32));
    let bytes_list_ty = radix_mir::MirType::semantic(types.array(byte));
    let int_list_ty = radix_mir::MirType::semantic(types.array(integer));
    let tensor_ty = tensor_type(types, element, dims);
    CaseTypes {
        element,
        element_ty: radix_mir::MirType::semantic(element),
        tensor_ty,
        bytes_list_ty,
        int_list_ty,
        byte_ty,
        word_ty,
        boolean,
        vacuum,
        number,
    }
}

/// Push the packed construction with a zero fill into `destination`, then the cell
/// writes. `seed` is the ignored construction seed operand.
fn construct_packed_tensor(
    builder: &mut EntryBuilder,
    case: &CaseTypes,
    dims: &[i64],
    writes: &[(Vec<i64>, i64)],
    seed: MirLocalId,
    destination: MirLocalId,
    span: Span,
) {
    let shape = builder.constant_list(dims, case.int_list_ty, span);
    builder.runtime_call(
        Some(destination),
        MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
        vec![
            MirOperand::Place(MirPlace::local(seed)),
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Place(MirPlace::local(shape)),
        ],
        case.tensor_ty,
        span,
    );
    for (coordinates, value) in writes {
        let index = builder.constant_list(coordinates, case.int_list_ty, span);
        builder.runtime_call(
            None,
            MirIntrinsic::Collection(MirCollectionOp::TensorSet),
            vec![
                MirOperand::Place(MirPlace::local(destination)),
                MirOperand::Place(MirPlace::local(index)),
                MirOperand::Constant(MirConstant::Int(*value)),
            ],
            case.vacuum,
            span,
        );
    }
}

thread_local! {
    /// The armed JIT image the generic entry callback serves.
    pub(super) static ARMED_IMAGE: RefCell<Option<radix_mir_clif::JitProgram>> =
        const { RefCell::new(None) };
}

/// Install the host bridge, enter the armed image on the runtime's own arena, clear the
/// bridge, and hand the image's status back to `run_program`. Every assertion this run
/// makes is inside the MIR itself, so no handle leaves the image.
///
/// # Safety
///
/// Obeys the runtime's C entry ABI and retains no arena pointer.
pub(super) unsafe extern "C" fn packed_bytes_entry(pointer: *const std::ffi::c_void) -> i32 {
    install_host_tensors(
        Vec::new(),
        PathBuf::from("packed-tensor-jit-bytes-parity"),
        FailureRendering {
            mode: radix::services::DiagnosticMode::Normal,
            pack: None,
        },
    );
    let incipit = ARMED_IMAGE.with(|armed| armed.borrow().as_ref().expect("armed image").incipit());
    // SAFETY: the image and its registered runtime symbols outlive the call, and the
    // pointer is the live root arena run_program supplied.
    let status = unsafe { incipit(pointer) };
    BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
    status
}

/// Build the single-entry program for `case`: construct the packed tensor and write its
/// cells; per leg export the byte image through `Convert` with the leg's byte-order
/// param, assert every exported byte and the byte count against the reference codec's
/// constants, re-import the image through `Convert`, and assert the round-tripped
/// cells, their linear ordinals, and the tensor's element count. A mismatch leg
/// exports a smaller tensor's image and imports it into the case's tensor type with an
/// eager recovery operand naming the constructed tensor, asserting the recovered cells.
/// One integer assertion result aggregates every check.
fn packed_bytes_program(
    case: &PackedBytesCase,
    types: &mut TypeTable,
    le: Symbol,
    be: Symbol,
) -> MirProgram {
    let shared = case_types(types, case.bits, case.signed, &case.dims);
    let CaseTypes {
        element,
        element_ty,
        tensor_ty,
        bytes_list_ty,
        int_list_ty,
        byte_ty,
        word_ty: _,
        boolean,
        vacuum: _,
        number,
    } = shared;
    let span = Span::default();
    // Local 0 is the ignored construction seed; local 1 holds the constructed tensor.
    let mut builder = EntryBuilder {
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
        ],
        statements: Vec::new(),
        values: 0,
        next_local: 2,
        all: None,
    };
    construct_packed_tensor(
        &mut builder,
        &shared,
        &case.dims,
        &case.writes,
        MirLocalId(0),
        MirLocalId(1),
        span,
    );
    for leg in &case.legs {
        let endian = match leg.endian {
            Endian::Le => le,
            Endian::Be => be,
        };
        let bytes = builder.fresh_local(bytes_list_ty, span);
        builder.convert_call(
            bytes,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: tensor_ty,
                target_ty: bytes_list_ty,
                params: vec![endian],
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            MirLocalId(1),
            bytes_list_ty,
            span,
        );
        for (at, expected) in leg.image.iter().enumerate() {
            let read = builder.read_at(
                bytes,
                i64::try_from(at).expect("byte ordinal"),
                byte_ty,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(read)),
                i64::from(*expected),
                boolean,
                span,
            );
        }
        let length = builder.fresh_local(number, span);
        builder.runtime_call(
            Some(length),
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(MirPlace::local(bytes))],
            number,
            span,
        );
        builder.equal(
            MirOperand::Place(MirPlace::local(length)),
            i64::try_from(leg.image.len()).expect("byte count"),
            boolean,
            span,
        );
        // For u6 rows of four cells, the high byte of each word is padding.
        // Import deliberately dirty bytes in both byte orders.
        let import_bytes = if case.name == "packed-u6-both-orders-and-recovery" {
            let mut items = Vec::new();
            for at in 0..leg.image.len() {
                let byte = builder.read_at(bytes, at as i64, byte_ty, span);
                let padding = match leg.endian {
                    Endian::Le => at % 4 == 3,
                    Endian::Be => at % 4 == 0,
                };
                let item = if padding {
                    let dirty = builder.fresh_local(byte_ty, span);
                    builder.assign_value(
                        dirty,
                        MirValueKind::Binary {
                            op: MirBinOp::BitOr,
                            lhs: MirOperand::Place(MirPlace::local(byte)),
                            rhs: MirOperand::Constant(MirConstant::Int(255)),
                        },
                        byte_ty,
                        span,
                    );
                    dirty
                } else {
                    byte
                };
                items.push(MirAggregateItem::Operand(MirOperand::Place(
                    MirPlace::local(item),
                )));
            }
            let list = builder.fresh_local(bytes_list_ty, span);
            builder.statements.push(MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(list),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: bytes_list_ty,
                        fields: MirAggregateFields::Ordered(items),
                    },
                },
                span,
            });
            list
        } else {
            bytes
        };
        let round = builder.fresh_local(tensor_ty, span);
        builder.convert_call(
            round,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: bytes_list_ty,
                target_ty: tensor_ty,
                params: vec![endian],
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            import_bytes,
            tensor_ty,
            span,
        );
        if case.name == "packed-u6-both-orders-and-recovery" {
            let normalized = builder.fresh_local(bytes_list_ty, span);
            builder.convert_call(
                normalized,
                MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: tensor_ty,
                    target_ty: bytes_list_ty,
                    params: vec![endian],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                },
                round,
                bytes_list_ty,
                span,
            );
            for (at, expected) in leg.image.iter().enumerate() {
                let read = builder.read_at(normalized, at as i64, byte_ty, span);
                builder.equal(
                    MirOperand::Place(MirPlace::local(read)),
                    i64::from(*expected),
                    boolean,
                    span,
                );
            }
        }
        for (coordinates, expected) in &leg.reads {
            let index = builder.constant_list(coordinates, int_list_ty, span);
            let read = builder.fresh_local(element_ty, span);
            builder.runtime_call(
                Some(read),
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(round)),
                    MirOperand::Place(MirPlace::local(index)),
                ],
                element_ty,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(read)),
                *expected,
                boolean,
                span,
            );
        }
        for (ordinal, expected) in &leg.ordinals {
            let read = builder.read_at(round, *ordinal, element_ty, span);
            builder.equal(
                MirOperand::Place(MirPlace::local(read)),
                *expected,
                boolean,
                span,
            );
        }
        let count = builder.fresh_local(number, span);
        builder.runtime_call(
            Some(count),
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(MirPlace::local(round))],
            number,
            span,
        );
        builder.equal(
            MirOperand::Place(MirPlace::local(count)),
            case.dims.iter().product::<i64>(),
            boolean,
            span,
        );
    }
    if let Some(mismatch) = &case.mismatch {
        let endian = match mismatch.endian {
            Endian::Le => le,
            Endian::Be => be,
        };
        let short_ty = tensor_type(types, element, &mismatch.short_dims);
        let short = builder.fresh_local(short_ty, span);
        let short_shape = builder.constant_list(&mismatch.short_dims, int_list_ty, span);
        builder.runtime_call(
            Some(short),
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Constant(MirConstant::Int(0)),
                MirOperand::Place(MirPlace::local(short_shape)),
            ],
            short_ty,
            span,
        );
        let short_bytes = builder.fresh_local(bytes_list_ty, span);
        builder.convert_call(
            short_bytes,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: short_ty,
                target_ty: bytes_list_ty,
                params: vec![endian],
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            short,
            bytes_list_ty,
            span,
        );
        // A zero-extent tensor has no cells to distinguish success from recovery.
        // Give the recovery operand a nonzero runtime shape while retaining the
        // conversion's zero-extent static type, then assert its length below.
        let recovery = if case.dims.iter().product::<i64>() == 0 {
            let sentinel = builder.fresh_local(tensor_ty, span);
            builder.runtime_call(
                Some(sentinel),
                MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Place(MirPlace::local(short_shape)),
                ],
                tensor_ty,
                span,
            );
            sentinel
        } else {
            MirLocalId(1)
        };
        let recovered = builder.fresh_local(tensor_ty, span);
        builder.convert_call(
            recovered,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: bytes_list_ty,
                target_ty: tensor_ty,
                params: vec![endian],
                recovery: Some(MirOperand::Place(MirPlace::local(recovery))),
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            short_bytes,
            tensor_ty,
            span,
        );
        if case.dims.iter().product::<i64>() == 0 {
            let count = builder.fresh_local(number, span);
            builder.runtime_call(
                Some(count),
                MirIntrinsic::Collection(MirCollectionOp::Length),
                vec![MirOperand::Place(MirPlace::local(recovered))],
                number,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(count)),
                mismatch.short_dims.iter().product::<i64>(),
                boolean,
                span,
            );
        }
        for (coordinates, expected) in &mismatch.reads {
            let index = builder.constant_list(coordinates, int_list_ty, span);
            let read = builder.fresh_local(element_ty, span);
            builder.runtime_call(
                Some(read),
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(recovered)),
                    MirOperand::Place(MirPlace::local(index)),
                ],
                element_ty,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(read)),
                *expected,
                boolean,
                span,
            );
        }
    }
    builder.finish(number, span)
}

/// A minimal entry whose packed byte conversions carry no `le|be` param: the
/// export-only form refuses at the tensor-to-bytes site; the import form lowers a
/// hinted export first and refuses at the bytes-to-tensor site.
fn hintless_program(decline_at_import: bool, types: &mut TypeTable, le: Symbol) -> MirProgram {
    let case = case_types(types, 6, false, &[2, 4]);
    let span = Span::default();
    let mut builder = EntryBuilder {
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: case.tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: case.tensor_ty,
                mutable: false,
                span,
            },
        ],
        statements: Vec::new(),
        values: 0,
        next_local: 2,
        all: None,
    };
    construct_packed_tensor(
        &mut builder,
        &case,
        &[2, 4],
        &[],
        MirLocalId(0),
        MirLocalId(1),
        span,
    );
    let bytes = builder.fresh_local(case.bytes_list_ty, span);
    builder.convert_call(
        bytes,
        MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: case.tensor_ty,
            target_ty: case.bytes_list_ty,
            params: if decline_at_import {
                vec![le]
            } else {
                Vec::new()
            },
            recovery: None,
            recovery_block: None,
            struct_defaults: Vec::new(),
        },
        MirLocalId(1),
        case.bytes_list_ty,
        span,
    );
    if decline_at_import {
        let round = builder.fresh_local(case.tensor_ty, span);
        builder.convert_call(
            round,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: case.bytes_list_ty,
                target_ty: case.tensor_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            bytes,
            case.tensor_ty,
            span,
        );
    }
    builder.finish(case.number, span)
}

/// Emit `case`'s validated MIR with the real runtime and bridge symbols (only upstream
/// target admission bypassed, `DeviceRoute::default()`) and arm `packed_bytes_entry`
/// with the image.
fn arm_packed_bytes_image<'a>(
    case: &PackedBytesCase,
    types: &'a mut TypeTable,
    interner: &'a Interner,
    le: Symbol,
    be: Symbol,
) -> ValidatedMir<'a> {
    let program = packed_bytes_program(case, types, le, be);
    let mut context = MirValidationContext::new(types);
    context.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, context).expect("valid packed bytes entry MIR");
    let interner = validated
        .validation()
        .interner
        .as_interner()
        .expect("interner context");
    let mut symbols = faber_rt_clif::runtime_symbols();
    symbols.extend(bridge_symbols());
    let jit = radix_mir_clif::emit_jit_with_device(
        &validated,
        interner,
        &symbols,
        &radix_mir_clif::capability::DeviceRoute::default(),
    )
    .expect("packed bytes entry JIT emission");
    ARMED_IMAGE.with(|armed| *armed.borrow_mut() = Some(jit));
    validated
}

/// Run and interpret one packed byte-image entry; return the JIT status and the
/// interpreter's own outcome for the same validated MIR.
fn run_packed_bytes_case(
    case: &PackedBytesCase,
) -> (i32, Option<Value>, Result<(), Vec<RunnerError>>) {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let le = interner.intern("le");
    let be = interner.intern("be");
    let validated = arm_packed_bytes_image(case, &mut types, &interner, le, be);
    // SAFETY: the C entry obeys the runtime's ABI and retains no arena pointer.
    let status = unsafe { faber_rt_clif::run_program(Vec::new(), packed_bytes_entry) };
    ARMED_IMAGE.with(|armed| armed.borrow_mut().take());
    let mut host = BufferHost::default();
    let outcome = run_entry_with_stats(&validated, &mut host).expect("interpreted entry");
    (status, outcome.return_value, outcome.result)
}

/// Validate and emit a hintless entry; the emission must decline, and the returned
/// error names the packed byte conversion's missing byte-order shape.
fn hintless_decline(
    program: MirProgram,
    types: &mut TypeTable,
    interner: &Interner,
) -> radix_mir_clif::ClifError {
    let mut context = MirValidationContext::new(types);
    context.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, context).expect("valid hintless entry MIR");
    let interner = validated
        .validation()
        .interner
        .as_interner()
        .expect("interner context");
    let mut symbols = faber_rt_clif::runtime_symbols();
    symbols.extend(bridge_symbols());
    match radix_mir_clif::emit_jit_with_device(
        &validated,
        interner,
        &symbols,
        &radix_mir_clif::capability::DeviceRoute::default(),
    ) {
        Ok(_) => panic!("a packed byte conversion without a byte order declines"),
        Err(error) => error,
    }
}

/// The reference codec's little- and big-endian byte images for one packed shape and
/// its coordinate writes: the storage both engines' exports must reproduce.
fn codec_images(
    bits: u8,
    signed: bool,
    dims: &[i64],
    writes: &[(Vec<i64>, i64)],
) -> (Vec<u8>, Vec<u8>) {
    let u64_dims: Vec<u64> = dims
        .iter()
        .map(|dim| u64::try_from(*dim).expect("extent"))
        .collect();
    let storage =
        DenseStorage::packed_zeros(bits, signed, &u64_dims).expect("packed codec storage");
    let tensor = TensorValue::try_contiguous_typed(storage, dims.to_vec()).expect("codec tensor");
    for (coordinates, value) in writes {
        let mut ordinal = 0_usize;
        for (coordinate, extent) in coordinates.iter().zip(dims) {
            ordinal = ordinal * usize::try_from(*extent).expect("extent")
                + usize::try_from(*coordinate).expect("coordinate");
        }
        tensor
            .set_value_at(ordinal, Value::Int(*value))
            .expect("codec store");
    }
    (
        tensor.data.to_bytes_le_be(false).expect("codec le bytes"),
        tensor.data.to_bytes_le_be(true).expect("codec be bytes"),
    )
}

/// Packed byte export/import round-trips with JIT/interpreter parity for both byte
/// orders, multi-row padding, and zero extents; a wrong-count import recovers through
/// its eager recovery operand; a conversion without a byte-order hint declines at
/// emission; and a deliberately wrong expectation fails on both engines.
#[test]
fn packed_tensor_jit_bytes_parity() {
    let u6_writes = vec![
        (vec![0, 0], 1_i64),
        (vec![0, 3], 63),
        (vec![1, 0], 2),
        (vec![1, 3], 42),
    ];
    let (u6_le, u6_be) = codec_images(6, false, &[2, 4], &u6_writes);
    let u6_reads = vec![
        (vec![0, 0], 1_i64),
        (vec![0, 1], 0),
        (vec![0, 3], 63),
        (vec![1, 0], 2),
        (vec![1, 3], 42),
    ];
    let u6_ordinals = vec![(3_i64, 63_i64), (7, 42)];
    let u3_writes = vec![
        (vec![0, 0], 5_i64),
        (vec![0, 10], 7),
        (vec![1, 0], 2),
        (vec![1, 10], 4),
    ];
    let (u3_le, u3_be) = codec_images(3, false, &[2, 11], &u3_writes);
    let i4_writes = vec![(vec![0, 0], -8_i64), (vec![0, 2], 7), (vec![1, 1], -1)];
    let (i4_le, i4_be) = codec_images(4, true, &[2, 3], &i4_writes);
    let cases = [
        PackedBytesCase {
            name: "packed-u6-both-orders-and-recovery",
            bits: 6,
            signed: false,
            dims: vec![2, 4],
            writes: u6_writes.clone(),
            legs: vec![
                BytesLeg {
                    endian: Endian::Le,
                    image: u6_le.clone(),
                    reads: u6_reads.clone(),
                    ordinals: u6_ordinals.clone(),
                },
                BytesLeg {
                    endian: Endian::Be,
                    image: u6_be.clone(),
                    reads: u6_reads,
                    ordinals: u6_ordinals,
                },
            ],
            mismatch: Some(MismatchLeg {
                short_dims: vec![1, 4],
                endian: Endian::Le,
                reads: vec![(vec![0, 0], 1), (vec![1, 3], 42)],
            }),
        },
        PackedBytesCase {
            name: "packed-u6-excess-be-recovery",
            bits: 6,
            signed: false,
            dims: vec![2, 4],
            writes: u6_writes.clone(),
            legs: Vec::new(),
            mismatch: Some(MismatchLeg {
                short_dims: vec![3, 4],
                endian: Endian::Be,
                reads: vec![(vec![0, 0], 1), (vec![1, 3], 42)],
            }),
        },
        PackedBytesCase {
            name: "packed-u6-short-be-recovery",
            bits: 6,
            signed: false,
            dims: vec![2, 4],
            writes: u6_writes.clone(),
            legs: Vec::new(),
            mismatch: Some(MismatchLeg {
                short_dims: vec![1, 4],
                endian: Endian::Be,
                reads: vec![(vec![0, 0], 1), (vec![1, 3], 42)],
            }),
        },
        PackedBytesCase {
            name: "packed-u6-zero-nonempty-bytes-recovery",
            bits: 6,
            signed: false,
            dims: vec![0, 4],
            writes: Vec::new(),
            legs: Vec::new(),
            mismatch: Some(MismatchLeg {
                short_dims: vec![1, 4],
                endian: Endian::Le,
                reads: Vec::new(),
            }),
        },
        PackedBytesCase {
            name: "packed-u3-multi-row-padding",
            bits: 3,
            signed: false,
            dims: vec![2, 11],
            writes: u3_writes,
            legs: vec![
                BytesLeg {
                    endian: Endian::Le,
                    image: u3_le,
                    reads: vec![
                        (vec![0, 0], 5),
                        (vec![0, 1], 0),
                        (vec![0, 10], 7),
                        (vec![1, 0], 2),
                        (vec![1, 10], 4),
                    ],
                    ordinals: vec![(10, 7), (21, 4)],
                },
                BytesLeg {
                    endian: Endian::Be,
                    image: u3_be,
                    reads: vec![(vec![0, 0], 5), (vec![0, 10], 7), (vec![1, 10], 4)],
                    ordinals: vec![(10, 7)],
                },
            ],
            mismatch: None,
        },
        PackedBytesCase {
            name: "packed-i4-signed",
            bits: 4,
            signed: true,
            dims: vec![2, 3],
            writes: i4_writes,
            legs: vec![
                BytesLeg {
                    endian: Endian::Le,
                    image: i4_le,
                    reads: vec![
                        (vec![0, 0], -8),
                        (vec![0, 1], 0),
                        (vec![0, 2], 7),
                        (vec![1, 1], -1),
                    ],
                    ordinals: vec![(2, 7), (4, -1)],
                },
                BytesLeg {
                    endian: Endian::Be,
                    image: i4_be,
                    reads: vec![(vec![0, 2], 7), (vec![1, 1], -1)],
                    ordinals: vec![],
                },
            ],
            mismatch: None,
        },
        PackedBytesCase {
            name: "packed-u3-zero-extents",
            bits: 3,
            signed: false,
            dims: vec![0, 8],
            writes: Vec::new(),
            legs: vec![
                BytesLeg {
                    endian: Endian::Le,
                    image: Vec::new(),
                    reads: Vec::new(),
                    ordinals: Vec::new(),
                },
                BytesLeg {
                    endian: Endian::Be,
                    image: Vec::new(),
                    reads: Vec::new(),
                    ordinals: Vec::new(),
                },
            ],
            mismatch: None,
        },
    ];
    for case in &cases {
        let (status, return_value, result) = run_packed_bytes_case(case);
        assert!(result.is_ok(), "interpreter outcome for {}", case.name);
        assert_eq!(
            return_value,
            Some(Value::Int(0)),
            "interpreter assertion result for {}",
            case.name
        );
        assert_eq!(status, 0, "JIT status for {}", case.name);
        assert_eq!(
            return_value,
            Some(Value::Int(i64::from(status))),
            "JIT and interpreter assertion result for {}",
            case.name
        );
    }

    // A deliberately wrong expectation fails on both engines: the byte constants and
    // the round-trip reads are live assertions, not tautologies.
    let mut wrong_image = u6_le;
    wrong_image[0] ^= 0x80;
    let wrong = PackedBytesCase {
        name: "packed-u6-wrong-expectations",
        bits: 6,
        signed: false,
        dims: vec![2, 4],
        writes: u6_writes,
        legs: vec![BytesLeg {
            endian: Endian::Le,
            image: wrong_image,
            reads: vec![(vec![0, 0], 2)],
            ordinals: Vec::new(),
        }],
        mismatch: None,
    };
    let (status, return_value, result) = run_packed_bytes_case(&wrong);
    assert!(result.is_ok(), "interpreter outcome for wrong expectations");
    assert_eq!(status, 1, "JIT rejects the wrong byte expectation");
    assert_eq!(
        return_value,
        Some(Value::Int(1)),
        "interpreter rejects the wrong byte expectation"
    );

    // A packed byte conversion without an explicit `le|be` param declines at emission.
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let le = interner.intern("le");
    let export_decline = hintless_decline(
        hintless_program(false, &mut types, le),
        &mut types,
        &interner,
    );
    assert_eq!(
        export_decline.shape,
        "tensor byte conversion without a byte order"
    );
    let import_decline = hintless_decline(
        hintless_program(true, &mut types, le),
        &mut types,
        &interner,
    );
    assert_eq!(
        import_decline.shape,
        "tensor from bytes without a byte order"
    );
}

/// The reference codec's row-padded word image for one packed shape and its
/// coordinate writes: the storage both engines' exports must reproduce.
fn codec_words(bits: u8, signed: bool, dims: &[i64], writes: &[(Vec<i64>, i64)]) -> Vec<u32> {
    let u64_dims: Vec<u64> = dims
        .iter()
        .map(|dim| u64::try_from(*dim).expect("extent"))
        .collect();
    let storage =
        DenseStorage::packed_zeros(bits, signed, &u64_dims).expect("packed codec storage");
    let tensor = TensorValue::try_contiguous_typed(storage, dims.to_vec()).expect("codec tensor");
    for (coordinates, value) in writes {
        let mut ordinal = 0_usize;
        for (coordinate, extent) in coordinates.iter().zip(dims) {
            ordinal = ordinal * usize::try_from(*extent).expect("extent")
                + usize::try_from(*coordinate).expect("coordinate");
        }
        tensor
            .set_value_at(ordinal, Value::Int(*value))
            .expect("codec store");
    }
    tensor
        .data
        .with_words_b32(|words| words.to_vec())
        .expect("codec words")
}

/// The widened row-major cells a packed tensor of `dims` holds after `writes`:
/// the element-typed flatten both engines must agree on.
fn packed_expected_cells(dims: &[i64], writes: &[(Vec<i64>, i64)]) -> Vec<i64> {
    let count = dims.iter().product::<i64>();
    let mut cells = vec![0; usize::try_from(count).expect("cell count")];
    for (coordinates, value) in writes {
        let mut ordinal = 0_i64;
        for (coordinate, extent) in coordinates.iter().zip(dims) {
            ordinal = ordinal * extent + coordinate;
        }
        cells[usize::try_from(ordinal).expect("ordinal")] = *value;
    }
    cells
}

/// One export/import leg over the whole-word image. Words carry no byte order:
/// a word is a word on every engine.
struct WordsLeg {
    /// The reference codec's expected word image of the export.
    image: Vec<u32>,
    /// Padding bits to set before import, one mask per word.
    dirty_masks: Option<Vec<u32>>,
    /// Cells read from the re-imported tensor: coordinates and the widened value.
    reads: Vec<(Vec<i64>, i64)>,
    /// Linear ordinal reads of the re-imported tensor: ordinal and widened value.
    ordinals: Vec<(i64, i64)>,
}

/// A wrong-count word import whose eager recovery must select the constructed tensor.
struct WordsMismatch {
    /// Extents of a smaller packed tensor whose export supplies too few words.
    short_dims: Vec<i64>,
    /// Cells read from the recovered tensor: coordinates and the widened value.
    reads: Vec<(Vec<i64>, i64)>,
}

/// One validated packed word-image entry: the MIR the fixture builds and what
/// every engine must show. Every leg also rides the element-typed flatten and
/// the flat-import pair over the same tensor.
struct PackedWordsCase {
    /// Case name for failure messages.
    name: &'static str,
    /// Packed element width in bits and its signedness.
    bits: u8,
    signed: bool,
    /// Tensor extents; packed storage keeps at least one axis.
    dims: Vec<i64>,
    /// Coordinate writes before export: coordinates and the value stored.
    writes: Vec<(Vec<i64>, i64)>,
    /// The word export/import legs.
    legs: Vec<WordsLeg>,
    /// The wrong-count import with eager recovery, when present.
    mismatch: Option<WordsMismatch>,
}

/// Build the single-entry program for `case`: construct the packed tensor and
/// write its cells; per leg export the word image through `Convert`, assert
/// every word and the word count against the reference codec's constants,
/// re-import the image through `Convert`, and assert the round-tripped cells,
/// their ordinals, and the element count; then flatten the tensor to its
/// element list and rebuild it through the `TensorFromFlat` collection route,
/// asserting every widened cell. A mismatch leg exports a smaller tensor's
/// words and imports them into the case's tensor type with an eager recovery
/// operand naming the constructed tensor, asserting the recovered cells. One
/// integer assertion result aggregates every check.
fn packed_words_program(case: &PackedWordsCase, types: &mut TypeTable) -> MirProgram {
    let shared = case_types(types, case.bits, case.signed, &case.dims);
    let CaseTypes {
        element,
        element_ty,
        tensor_ty,
        int_list_ty,
        word_ty,
        boolean,
        number,
        ..
    } = shared;
    let words_list_ty = word_list_ty(types);
    let span = Span::default();
    // Local 0 is the ignored construction seed; local 1 holds the constructed tensor.
    let mut builder = EntryBuilder {
        locals: vec![
            MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
            MirLocal {
                id: MirLocalId(1),
                name: None,
                ty: tensor_ty,
                mutable: false,
                span,
            },
        ],
        statements: Vec::new(),
        values: 0,
        next_local: 2,
        all: None,
    };
    construct_packed_tensor(
        &mut builder,
        &shared,
        &case.dims,
        &case.writes,
        MirLocalId(0),
        MirLocalId(1),
        span,
    );
    let cells = packed_expected_cells(&case.dims, &case.writes);
    let shape = builder.constant_list(&case.dims, int_list_ty, span);
    for leg in &case.legs {
        let words = builder.fresh_local(words_list_ty, span);
        builder.convert_call(
            words,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: tensor_ty,
                target_ty: words_list_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            MirLocalId(1),
            words_list_ty,
            span,
        );
        for (at, expected) in leg.image.iter().enumerate() {
            let read = builder.read_at(
                words,
                i64::try_from(at).expect("word ordinal"),
                word_ty,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(read)),
                i64::from(*expected),
                boolean,
                span,
            );
        }
        let length = builder.fresh_local(number, span);
        builder.runtime_call(
            Some(length),
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(MirPlace::local(words))],
            number,
            span,
        );
        builder.equal(
            MirOperand::Place(MirPlace::local(length)),
            i64::try_from(leg.image.len()).expect("word count"),
            boolean,
            span,
        );
        let import_words = if let Some(masks) = &leg.dirty_masks {
            assert_eq!(masks.len(), leg.image.len());
            let mut items = Vec::new();
            for (at, mask) in masks.iter().enumerate() {
                let word =
                    builder.read_at(words, i64::try_from(at).expect("ordinal"), word_ty, span);
                let dirty = builder.fresh_local(word_ty, span);
                builder.assign_value(
                    dirty,
                    MirValueKind::Binary {
                        op: MirBinOp::BitOr,
                        lhs: MirOperand::Place(MirPlace::local(word)),
                        rhs: MirOperand::Constant(MirConstant::Int(i64::from(*mask))),
                    },
                    word_ty,
                    span,
                );
                builder.equal(
                    MirOperand::Place(MirPlace::local(dirty)),
                    i64::from(leg.image[at] | mask),
                    boolean,
                    span,
                );
                items.push(MirAggregateItem::Operand(MirOperand::Place(
                    MirPlace::local(dirty),
                )));
            }
            let list = builder.fresh_local(words_list_ty, span);
            builder.statements.push(MirStatement {
                kind: MirStatementKind::Construct {
                    destination: MirPlace::local(list),
                    aggregate: MirAggregate {
                        kind: MirAggregateKind::Array,
                        ty: words_list_ty,
                        fields: MirAggregateFields::Ordered(items),
                    },
                },
                span,
            });
            list
        } else {
            words
        };
        let round = builder.fresh_local(tensor_ty, span);
        builder.convert_call(
            round,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: words_list_ty,
                target_ty: tensor_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            import_words,
            tensor_ty,
            span,
        );
        if leg.dirty_masks.is_some() {
            let normalized = builder.fresh_local(words_list_ty, span);
            builder.convert_call(
                normalized,
                MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: tensor_ty,
                    target_ty: words_list_ty,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                },
                round,
                words_list_ty,
                span,
            );
            for (at, expected) in leg.image.iter().enumerate() {
                let read = builder.read_at(
                    normalized,
                    i64::try_from(at).expect("ordinal"),
                    word_ty,
                    span,
                );
                builder.equal(
                    MirOperand::Place(MirPlace::local(read)),
                    i64::from(*expected),
                    boolean,
                    span,
                );
            }
        }
        for (coordinates, expected) in &leg.reads {
            let index = builder.constant_list(coordinates, int_list_ty, span);
            let read = builder.fresh_local(element_ty, span);
            builder.runtime_call(
                Some(read),
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(round)),
                    MirOperand::Place(MirPlace::local(index)),
                ],
                element_ty,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(read)),
                *expected,
                boolean,
                span,
            );
        }
        for (ordinal, expected) in &leg.ordinals {
            let read = builder.read_at(round, *ordinal, element_ty, span);
            builder.equal(
                MirOperand::Place(MirPlace::local(read)),
                *expected,
                boolean,
                span,
            );
        }
        let count = builder.fresh_local(number, span);
        builder.runtime_call(
            Some(count),
            MirIntrinsic::Collection(MirCollectionOp::Length),
            vec![MirOperand::Place(MirPlace::local(round))],
            number,
            span,
        );
        builder.equal(
            MirOperand::Place(MirPlace::local(count)),
            case.dims.iter().product::<i64>(),
            boolean,
            span,
        );
        assert_eq!(
            leg.reads.len(),
            cells.len(),
            "{}: every widened cell is asserted by coordinate on the re-import",
            case.name
        );
        assert_eq!(
            leg.ordinals.len(),
            cells.len(),
            "{}: every widened cell is asserted by ordinal on the re-import",
            case.name
        );
    }
    // The element-typed flatten and its flat-import pair: the same tensor crosses
    // both directions cell by cell while the word image crosses it word by word.
    let flat = builder.fresh_local(element_list_ty(types, element), span);
    builder.convert_call(
        flat,
        MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: tensor_ty,
            target_ty: element_list_ty(types, element),
            params: Vec::new(),
            recovery: None,
            recovery_block: None,
            struct_defaults: Vec::new(),
        },
        MirLocalId(1),
        element_list_ty(types, element),
        span,
    );
    for (ordinal, expected) in cells.iter().enumerate() {
        let read = builder.read_at(
            flat,
            i64::try_from(ordinal).expect("cell ordinal"),
            element_ty,
            span,
        );
        builder.equal(
            MirOperand::Place(MirPlace::local(read)),
            *expected,
            boolean,
            span,
        );
    }
    let rebuilt = builder.fresh_local(tensor_ty, span);
    builder.runtime_call(
        Some(rebuilt),
        MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(flat)),
            MirOperand::Place(MirPlace::local(shape)),
        ],
        tensor_ty,
        span,
    );
    for (ordinal, expected) in cells.iter().enumerate() {
        let read = builder.read_at(
            rebuilt,
            i64::try_from(ordinal).expect("cell ordinal"),
            element_ty,
            span,
        );
        builder.equal(
            MirOperand::Place(MirPlace::local(read)),
            *expected,
            boolean,
            span,
        );
    }
    let count = builder.fresh_local(number, span);
    builder.runtime_call(
        Some(count),
        MirIntrinsic::Collection(MirCollectionOp::Length),
        vec![MirOperand::Place(MirPlace::local(rebuilt))],
        number,
        span,
    );
    builder.equal(
        MirOperand::Place(MirPlace::local(count)),
        case.dims.iter().product::<i64>(),
        boolean,
        span,
    );
    if let Some(mismatch) = &case.mismatch {
        let short_ty = tensor_type(types, element, &mismatch.short_dims);
        let short = builder.fresh_local(short_ty, span);
        let short_shape = builder.constant_list(&mismatch.short_dims, int_list_ty, span);
        builder.runtime_call(
            Some(short),
            MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(0))),
                MirOperand::Constant(MirConstant::Int(0)),
                MirOperand::Place(MirPlace::local(short_shape)),
            ],
            short_ty,
            span,
        );
        let short_words = builder.fresh_local(words_list_ty, span);
        builder.convert_call(
            short_words,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: short_ty,
                target_ty: words_list_ty,
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            short,
            words_list_ty,
            span,
        );
        // A zero-extent tensor has no cells to distinguish success from recovery.
        // Give the recovery operand a nonzero runtime shape while retaining the
        // conversion's zero-extent static type, then assert its length below.
        let recovery = if case.dims.iter().product::<i64>() == 0 {
            let sentinel = builder.fresh_local(tensor_ty, span);
            builder.runtime_call(
                Some(sentinel),
                MirIntrinsic::Collection(MirCollectionOp::TensorCreate),
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(0)),
                    MirOperand::Place(MirPlace::local(short_shape)),
                ],
                tensor_ty,
                span,
            );
            sentinel
        } else {
            MirLocalId(1)
        };
        let recovered = builder.fresh_local(tensor_ty, span);
        builder.convert_call(
            recovered,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: words_list_ty,
                target_ty: tensor_ty,
                params: Vec::new(),
                recovery: Some(MirOperand::Place(MirPlace::local(recovery))),
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            short_words,
            tensor_ty,
            span,
        );
        let short_flat = builder.fresh_local(element_list_ty(types, element), span);
        builder.convert_call(
            short_flat,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: short_ty,
                target_ty: element_list_ty(types, element),
                params: Vec::new(),
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            short,
            element_list_ty(types, element),
            span,
        );
        let recovered_flat = builder.fresh_local(tensor_ty, span);
        builder.convert_call(
            recovered_flat,
            MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: element_list_ty(types, element),
                target_ty: tensor_ty,
                params: Vec::new(),
                recovery: Some(MirOperand::Place(MirPlace::local(recovery))),
                recovery_block: None,
                struct_defaults: Vec::new(),
            },
            short_flat,
            tensor_ty,
            span,
        );
        if case.dims.iter().product::<i64>() == 0 {
            for tensor in [recovered, recovered_flat] {
                let count = builder.fresh_local(number, span);
                builder.runtime_call(
                    Some(count),
                    MirIntrinsic::Collection(MirCollectionOp::Length),
                    vec![MirOperand::Place(MirPlace::local(tensor))],
                    number,
                    span,
                );
                builder.equal(
                    MirOperand::Place(MirPlace::local(count)),
                    mismatch.short_dims.iter().product::<i64>(),
                    boolean,
                    span,
                );
            }
        }
        for (coordinates, expected) in &mismatch.reads {
            let index = builder.constant_list(coordinates, int_list_ty, span);
            let read = builder.fresh_local(element_ty, span);
            builder.runtime_call(
                Some(read),
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(recovered_flat)),
                    MirOperand::Place(MirPlace::local(index)),
                ],
                element_ty,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(read)),
                *expected,
                boolean,
                span,
            );
        }
        for (coordinates, expected) in &mismatch.reads {
            let index = builder.constant_list(coordinates, int_list_ty, span);
            let read = builder.fresh_local(element_ty, span);
            builder.runtime_call(
                Some(read),
                MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                vec![
                    MirOperand::Place(MirPlace::local(recovered)),
                    MirOperand::Place(MirPlace::local(index)),
                ],
                element_ty,
                span,
            );
            builder.equal(
                MirOperand::Place(MirPlace::local(read)),
                *expected,
                boolean,
                span,
            );
        }
    }
    builder.finish(number, span)
}

/// Intern one `lista<b32>` type: the whole-word image element.
fn word_list_ty(types: &mut TypeTable) -> radix_mir::MirType {
    let word = types.bits(BitsWidth::B32);
    radix_mir::MirType::semantic(types.array(word))
}

/// Intern one `lista<element>` type: the element-typed flatten target.
fn element_list_ty(types: &mut TypeTable, element: TypeId) -> radix_mir::MirType {
    radix_mir::MirType::semantic(types.array(element))
}

/// Validate, JIT-emit with the real runtime and bridge symbols (only upstream
/// target admission bypassed, `DeviceRoute::default()`), and arm the image for
/// the generic `packed_bytes_entry`.
fn arm_packed_words_image<'a>(
    program: MirProgram,
    types: &'a mut TypeTable,
    interner: &'a Interner,
) -> ValidatedMir<'a> {
    let mut context = MirValidationContext::new(types);
    context.interner = MirInterner::Borrowed(interner);
    let validated = ValidatedMir::new(program, context).expect("valid packed words entry MIR");
    let interner = validated
        .validation()
        .interner
        .as_interner()
        .expect("interner context");
    let mut symbols = faber_rt_clif::runtime_symbols();
    symbols.extend(bridge_symbols());
    let jit = radix_mir_clif::emit_jit_with_device(
        &validated,
        interner,
        &symbols,
        &radix_mir_clif::capability::DeviceRoute::default(),
    )
    .expect("packed words entry JIT emission");
    ARMED_IMAGE.with(|armed| *armed.borrow_mut() = Some(jit));
    validated
}

/// Run and interpret one packed word-image entry; return the JIT status and the
/// interpreter's own outcome for the same validated MIR.
fn run_packed_words_case(
    case: &PackedWordsCase,
) -> (i32, Option<Value>, Result<(), Vec<RunnerError>>) {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let program = packed_words_program(case, &mut types);
    let validated = arm_packed_words_image(program, &mut types, &interner);
    // SAFETY: the C entry obeys the runtime's ABI and retains no arena pointer.
    let status = unsafe { faber_rt_clif::run_program(Vec::new(), packed_bytes_entry) };
    ARMED_IMAGE.with(|armed| armed.borrow_mut().take());
    let mut host = BufferHost::default();
    let outcome = run_entry_with_stats(&validated, &mut host).expect("interpreted entry");
    (status, outcome.return_value, outcome.result)
}

/// Packed word export/import round-trips with JIT/interpreter parity: the u3
/// and i63 crossings, multi-row padding, zero extents, a wrong-count import's
/// eager recovery, and the element-typed flatten and flat-import pair. A
/// deliberately wrong expectation fails on both engines: the word constants
/// and the round-trip reads are live assertions, not tautologies.
#[test]
fn packed_tensor_jit_words_parity() {
    let u3_writes = vec![
        (vec![0, 0], 5_i64),
        (vec![0, 10], 7),
        (vec![1, 0], 2),
        (vec![1, 10], 4),
    ];
    let u3_words = codec_words(3, false, &[2, 11], &u3_writes);
    let u3_cells = packed_expected_cells(&[2, 11], &u3_writes);
    let i63_writes = vec![
        (vec![0, 0], -(1_i64 << 62)),
        (vec![0, 2], 7),
        (vec![1, 1], (1_i64 << 62) - 1),
    ];
    let i63_words = codec_words(63, true, &[2, 3], &i63_writes);
    let i63_cells = packed_expected_cells(&[2, 3], &i63_writes);
    assert_eq!(u3_words, [0xc000_0005, 1, 2, 1]);
    assert_eq!(
        i63_words,
        [
            0,
            0x4000_0000,
            0,
            0xc000_0000,
            1,
            0,
            0,
            0x8000_0000,
            0xffff_ffff,
            0x1fff_ffff,
            0,
            0
        ]
    );
    let u6_writes = vec![(vec![0, 0], 1_i64), (vec![1, 3], 42)];
    let u6_words = codec_words(6, false, &[2, 4], &u6_writes);
    let u6_cells = packed_expected_cells(&[2, 4], &u6_writes);
    assert_eq!(u3_words.len(), 4, "[2,11] at 3 bits pads two words per row");
    assert_eq!(
        i63_words.len(),
        12,
        "[2,3] at 63 bits pads six words per row"
    );
    let zero_words = codec_words(3, false, &[0, 8], &[]);
    assert!(zero_words.is_empty(), "zero extents hold no words");
    let ordinal_reads = |cells: &[i64]| -> Vec<(i64, i64)> {
        cells
            .iter()
            .enumerate()
            .map(|(ordinal, value)| (i64::try_from(ordinal).expect("ordinal"), *value))
            .collect()
    };
    let coordinate_reads = |cells: &[i64], inner: i64| -> Vec<(Vec<i64>, i64)> {
        cells
            .iter()
            .enumerate()
            .map(|(ordinal, value)| {
                let ordinal = i64::try_from(ordinal).expect("ordinal");
                (vec![ordinal / inner, ordinal % inner], *value)
            })
            .collect()
    };
    let cases = [
        PackedWordsCase {
            name: "packed-u3-words-multi-row-padding",
            bits: 3,
            signed: false,
            dims: vec![2, 11],
            writes: u3_writes.clone(),
            legs: vec![WordsLeg {
                image: u3_words,
                dirty_masks: Some(vec![0, 0xffff_fffe, 0, 0xffff_fffe]),
                reads: coordinate_reads(&u3_cells, 11),
                ordinals: ordinal_reads(&u3_cells),
            }],
            mismatch: None,
        },
        PackedWordsCase {
            name: "packed-i63-words-crossing",
            bits: 63,
            signed: true,
            dims: vec![2, 3],
            writes: i63_writes.clone(),
            legs: vec![WordsLeg {
                image: i63_words,
                dirty_masks: None,
                reads: coordinate_reads(&i63_cells, 3),
                ordinals: ordinal_reads(&i63_cells),
            }],
            mismatch: None,
        },
        PackedWordsCase {
            name: "packed-u3-words-zero-extents",
            bits: 3,
            signed: false,
            dims: vec![0, 8],
            writes: Vec::new(),
            legs: vec![WordsLeg {
                image: Vec::new(),
                dirty_masks: None,
                reads: Vec::new(),
                ordinals: Vec::new(),
            }],
            mismatch: None,
        },
        PackedWordsCase {
            name: "packed-u6-excess-words-recovery",
            bits: 6,
            signed: false,
            dims: vec![2, 4],
            writes: u6_writes.clone(),
            legs: Vec::new(),
            mismatch: Some(WordsMismatch {
                short_dims: vec![3, 4],
                reads: vec![(vec![0, 0], 1), (vec![1, 3], 42)],
            }),
        },
        PackedWordsCase {
            name: "packed-u6-zero-nonempty-words-recovery",
            bits: 6,
            signed: false,
            dims: vec![0, 4],
            writes: Vec::new(),
            legs: Vec::new(),
            mismatch: Some(WordsMismatch {
                short_dims: vec![1, 4],
                reads: Vec::new(),
            }),
        },
        PackedWordsCase {
            name: "packed-u6-words-recovery",
            bits: 6,
            signed: false,
            dims: vec![2, 4],
            writes: u6_writes.clone(),
            legs: vec![WordsLeg {
                image: u6_words.clone(),
                dirty_masks: None,
                reads: coordinate_reads(&u6_cells, 4),
                ordinals: ordinal_reads(&u6_cells),
            }],
            mismatch: Some(WordsMismatch {
                short_dims: vec![1, 4],
                reads: vec![(vec![0, 0], 1), (vec![1, 3], 42)],
            }),
        },
    ];
    for case in &cases {
        let (status, return_value, result) = run_packed_words_case(case);
        assert!(result.is_ok(), "interpreter outcome for {}", case.name);
        assert_eq!(
            return_value,
            Some(Value::Int(0)),
            "interpreter assertion result for {}",
            case.name
        );
        assert_eq!(status, 0, "JIT status for {}", case.name);
        assert_eq!(
            return_value,
            Some(Value::Int(i64::from(status))),
            "JIT and interpreter assertion result for {}",
            case.name
        );
    }

    // A deliberately wrong expectation fails on both engines: flipping one word
    // of the export image must reject the entry on the JIT and the interpreter.
    let mut wrong_words = u6_words;
    wrong_words[0] ^= 1;
    let wrong = PackedWordsCase {
        name: "packed-u6-words-wrong-expectations",
        bits: 6,
        signed: false,
        dims: vec![2, 4],
        writes: u6_writes,
        legs: vec![WordsLeg {
            image: wrong_words,
            dirty_masks: None,
            reads: coordinate_reads(&u6_cells, 4),
            ordinals: ordinal_reads(&u6_cells),
        }],
        mismatch: None,
    };
    let (status, return_value, result) = run_packed_words_case(&wrong);
    assert!(result.is_ok(), "interpreter outcome for wrong expectations");
    assert_eq!(status, 1, "JIT rejects the wrong word expectation");
    assert_eq!(
        return_value,
        Some(Value::Int(1)),
        "interpreter rejects the wrong word expectation"
    );
}
