//! Byte-view conversion lowering tests: scalar decode, byte copy-out, and tensor
//! decode all read the checked view record instead of an owned byte list.

use super::*;

#[path = "packed_bytes_tensor_test.rs"]
mod packed_bytes_tensor_test;

#[test]
fn byte_view_conversion_decodes_a_scalar_off_the_view() {
    let mut types = TypeTable::new();
    let size = types.intern_index(IndexExpr::Literal(4));
    let byte = types.bits(BitsWidth::B8);
    let bounded = types.bounded_array(byte, size);
    let view =
        MirType::semantic(types.reference(radix_types::SemanticMutability::Immutable, bounded));
    let raw = MirType::semantic(types.array(byte));
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let value = MirType::semantic(u32_ty);
    let mut interner = Interner::new();
    let mut statements = byte_view_statements(view);
    statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: view,
                    target_ty: value,
                    params: vec![interner.intern("le")],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                return_ty: value,
            },
        },
        span: sample_span(),
    });
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, raw), local(1, view), local(2, value)],
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: Some(ty(&types, Primitive::String)),
        is_async: false,
        is_generator: false,
    });
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let object = lower_program(&input).expect("a byte view decodes a scalar");
    assert!(names(&object, crate::abi::BYTE_LIST_READ_SCALAR.name));
    assert!(
        !names(&object, crate::abi::LIST_READ_SCALAR.name),
        "the decode must read the view's borrowed carrier, not an owned byte list"
    );
    assert!(
        !names(&object, crate::abi::LIST_LEN.name),
        "the decode must check the carrier's visible length, not a raw list handle"
    );
    assert!(!names(&object, crate::abi::BYTE_LIST_SLICE.name));
}

#[test]
fn byte_view_conversion_copies_out_to_an_owned_byte_list() {
    let mut types = TypeTable::new();
    let size = types.intern_index(IndexExpr::Literal(4));
    let byte = types.bits(BitsWidth::B8);
    let bounded = types.bounded_array(byte, size);
    let view =
        MirType::semantic(types.reference(radix_types::SemanticMutability::Immutable, bounded));
    let raw = MirType::semantic(types.array(byte));
    let mut interner = Interner::new();
    let mut statements = byte_view_statements(view);
    statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: view,
                    target_ty: raw,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                return_ty: raw,
            },
        },
        span: sample_span(),
    });
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, raw), local(1, view), local(2, raw)],
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: Some(ty(&types, Primitive::String)),
        is_async: false,
        is_generator: false,
    });
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let object = lower_program(&input).expect("a byte view copies out");
    assert!(names(&object, crate::abi::BYTE_LIST_SLICE.name));
    assert!(
        !names(&object, crate::abi::LIST_SLICE.name),
        "the copy-out must read the view's borrowed carrier, not slice an owned byte list"
    );
    assert!(!names(&object, crate::abi::LIST_RANGE.name));
    assert!(!names(&object, crate::abi::LIST_READ_SCALAR.name));
}

#[test]
fn byte_view_conversion_decodes_a_tensor_off_the_view() {
    let mut types = TypeTable::new();
    let size = types.intern_index(IndexExpr::Literal(4));
    let byte = types.bits(BitsWidth::B8);
    let bounded = types.bounded_array(byte, size);
    let view =
        MirType::semantic(types.reference(radix_types::SemanticMutability::Immutable, bounded));
    let raw = MirType::semantic(types.array(byte));
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let extent = types.intern_index(IndexExpr::Literal(1));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(u32_ty, shape)));
    let mut interner = Interner::new();
    let mut statements = byte_view_statements(view);
    statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: view,
                    target_ty: tensor,
                    params: vec![interner.intern("le")],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                return_ty: tensor,
            },
        },
        span: sample_span(),
    });
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, raw), local(1, view), local(2, tensor)],
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: Some(ty(&types, Primitive::String)),
        is_async: false,
        is_generator: false,
    });
    let route = crate::capability::DeviceRoute::default();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: Some(&route),
    };
    let object = lower_program(&input).expect("a byte view decodes a tensor");
    assert!(names(&object, crate::abi::device::BYTE_LIST_TENSOR.name));
    assert!(
        !names(&object, crate::abi::device::TENSOR_FROM_BYTES.name),
        "the decode must read the view's borrowed carrier, not an owned byte list"
    );
    assert!(!names(&object, crate::abi::BYTE_LIST_SLICE.name));
}

/// An ordinary byte reference converts off the owned byte list its slot carries.
///
/// The conversion's source type is the peeled payload (the carrier), so the owned-list
/// decode runs; none of the byte-view helpers may appear for a non-view operand.
#[test]
fn ordinary_byte_reference_conversion_reads_the_owned_list() {
    let mut types = TypeTable::new();
    let size = types.intern_index(IndexExpr::Literal(4));
    let byte = types.bits(BitsWidth::B8);
    let bounded = types.bounded_array(byte, size);
    let payload = MirType::semantic(bounded);
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let value = MirType::semantic(u32_ty);
    let mut interner = Interner::new();
    let statements = vec![MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: payload,
                    target_ty: value,
                    params: vec![interner.intern("le")],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                return_ty: value,
            },
        },
        span: sample_span(),
    }];
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, payload), local(1, payload), local(2, value)],
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: Some(ty(&types, Primitive::String)),
        is_async: false,
        is_generator: false,
    });
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let object = lower_program(&input).expect("an ordinary byte reference decodes a scalar");
    assert!(names(
        &object,
        crate::abi::PACKED_BYTE_LIST_READ_SCALAR.name
    ));
    assert!(
        !names(&object, crate::abi::BYTE_VIEW_READ_SCALAR.name),
        "an ordinary byte reference holds an owned byte list, not a view record"
    );
    assert!(!names(&object, crate::abi::BYTE_VIEW.name));
    assert!(!names(&object, crate::abi::BYTE_LIST_VIEW.name));
    assert!(!names(&object, crate::abi::BYTE_VIEW_BYTES.name));
}

/// An index projection on a view-typed place reads through the view's window.
///
/// The static window bounds the index before `BYTE_VIEW_GET` reads the backing list, so a
/// longer source list cannot leak bytes the view excludes.
#[test]
fn byte_view_place_index_reads_through_the_view_window() {
    let mut types = TypeTable::new();
    let size = types.intern_index(IndexExpr::Literal(2));
    let byte = types.bits(BitsWidth::B8);
    let bounded = types.bounded_array(byte, size);
    let view =
        MirType::semantic(types.reference(radix_types::SemanticMutability::Immutable, bounded));
    let byte_cell = MirType::semantic(byte);
    let raw = MirType::semantic(types.array(byte));
    let mut place = MirPlace::local(MirLocalId(1));
    place
        .projections
        .push(MirProjection::Index(MirOperand::Constant(
            MirConstant::Int(1),
        )));
    let statements = vec![
        MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: Some(MirPlace::local(MirLocalId(1))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(MirCollectionOp::ByteViewChecked),
                    args: vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Constant(MirConstant::Int(1)),
                    ],
                    return_ty: view,
                },
            },
            span: sample_span(),
        },
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(2)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Operand(MirOperand::Place(place)),
                    ty: byte_cell,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        },
    ];
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, raw), local(1, view), local(2, byte_cell)],
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: Some(ty(&types, Primitive::String)),
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let object = lower_program(&input).expect("a view place index lowers");
    assert!(names(&object, crate::abi::BYTE_LIST_GET.name));
    assert!(
        !names(&object, crate::abi::LIST_GET.name),
        "the read must not go through the backing list directly"
    );
    assert!(!names(&object, crate::abi::BYTE_VIEW.name));
}

#[test]
fn byte_view_conversion_decodes_a_vector_off_the_carrier_without_list_copy() {
    let mut types = TypeTable::new();
    let size = types.intern_index(IndexExpr::Literal(8));
    let byte = types.bits(BitsWidth::B8);
    let bounded = types.bounded_array(byte, size);
    let view =
        MirType::semantic(types.reference(radix_types::SemanticMutability::Immutable, bounded));
    let raw = MirType::semantic(types.array(byte));
    let u32_ty = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let lanes = types.intern_index(IndexExpr::Literal(2));
    let vector = MirType::semantic(types.intern(Type::Vector(u32_ty, lanes)));
    let mut interner = Interner::new();
    let mut statements = byte_view_statements(view);
    statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(2))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: view,
                    target_ty: vector,
                    params: vec![interner.intern("le")],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                return_ty: vector,
            },
        },
        span: sample_span(),
    });
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, raw), local(1, view), local(2, vector)],
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: Some(ty(&types, Primitive::String)),
        is_async: false,
        is_generator: false,
    });
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    let object = lower_program(&input).expect("a byte view decodes a vector");
    assert!(names(&object, crate::abi::BYTE_LIST_REWIDTH.name));
    assert!(
        !names(&object, crate::abi::BYTE_LIST_SLICE.name),
        "vector decode must consume the carrier directly without materializing a byte list"
    );
    assert!(!names(&object, crate::abi::LIST_REWIDTH.name));
    assert!(!names(&object, crate::abi::LIST_SLICE.name));
    assert!(!names(&object, crate::abi::LIST_RANGE.name));
}

#[test]
fn byte_view_unguarded_bare_op_is_refused_by_clif() {
    let mut types = TypeTable::new();
    let size = types.intern_index(IndexExpr::Literal(2));
    let byte = types.bits(BitsWidth::B8);
    let bounded = types.bounded_array(byte, size);
    let view =
        MirType::semantic(types.reference(radix_types::SemanticMutability::Immutable, bounded));
    let raw = MirType::semantic(types.array(byte));
    let statements = vec![MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::ByteView),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(0)),
                ],
                return_ty: view,
            },
        },
        span: sample_span(),
    }];
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, raw), local(1, view)],
        temps: Vec::new(),
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: Some(ty(&types, Primitive::String)),
        is_async: false,
        is_generator: false,
    });
    let interner = Interner::new();
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    assert!(
        lower_program(&input).is_err(),
        "bare unguarded MirCollectionOp::ByteView must be refused by CLIF lowering"
    );
}

/// The view-creation prefix the byte-view conversion tests share.
fn byte_view_statements(view: MirType) -> Vec<MirStatement> {
    vec![MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::local(MirLocalId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::ByteViewChecked),
                args: vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(0)),
                ],
                return_ty: view,
            },
        },
        span: sample_span(),
    }]
}
