//! Byte-view conversion lowering tests: scalar decode, byte copy-out, and tensor
//! decode all read the checked view record instead of an owned byte list.

use super::*;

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
    assert!(names(&object, crate::abi::BYTE_VIEW_READ_SCALAR.name));
    assert!(
        !names(&object, crate::abi::LIST_READ_SCALAR.name),
        "the decode must read the view's window, not an owned byte list"
    );
    assert!(
        !names(&object, crate::abi::LIST_LEN.name),
        "the view type owns the length, so no runtime list length is read"
    );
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
    assert!(names(&object, crate::abi::BYTE_VIEW_BYTES.name));
    assert!(
        !names(&object, crate::abi::LIST_SLICE.name),
        "the copy-out must read the view's window, not slice an owned byte list"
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
    assert!(names(&object, crate::abi::device::BYTE_VIEW_TENSOR.name));
    assert!(
        !names(&object, crate::abi::device::TENSOR_FROM_BYTES.name),
        "the decode must read the view's window, not an owned byte list"
    );
}

/// The view-creation prefix the byte-view conversion tests share.
fn byte_view_statements(view: MirType) -> Vec<MirStatement> {
    vec![MirStatement {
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
    }]
}
