//! Lowering tests verifying `Rep::PackedBytes` (`list<b8>`) decodes directly into dense,
//! packed-int, and record tensors without emitting `PACKED_BYTE_LIST_TO_LIST`.

use super::*;

fn lower_bytes_to_tensor(
    types: &TypeTable,
    interner: &Interner,
    bytes: MirType,
    tensor: MirType,
    hint: radix_lexer::Symbol,
) -> Vec<u8> {
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, bytes), local(1, tensor)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Convert(MirConversion {
                store: None,
                flavor: MirConversionFlavor::Runtime,
                source_ty: bytes,
                target_ty: tensor,
                params: vec![hint],
                recovery: None,
                recovery_block: None,
                struct_defaults: Vec::new(),
            }),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            Some(MirPlace::local(MirLocalId(1))),
            tensor,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let structs = StructMeta::default();
    let input = ProgramInput {
        structs: &structs,
        program: &program,
        types,
        interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };
    lower_program(&input).expect("packed bytes tensor conversion lowers")
}

#[test]
fn packed_bytes_dense_tensor_skips_list_expansion() {
    let mut types = TypeTable::new();
    let byte = types.bits(BitsWidth::B8);
    let bytes = MirType::semantic(types.array(byte));
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let extent = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(f32_ty, shape)));
    let mut interner = Interner::new();
    let le = interner.intern("le");

    let object = lower_bytes_to_tensor(&types, &interner, bytes, tensor, le);
    assert!(names(
        &object,
        crate::abi::device::TENSOR_FROM_PACKED_BYTES.name
    ));
    assert!(
        !names(&object, crate::abi::PACKED_BYTE_LIST_TO_LIST.name),
        "dense decode must not expand PackedByteList into a polymorphic List"
    );
    assert!(!names(&object, crate::abi::device::TENSOR_FROM_BYTES.name));
}

#[test]
fn packed_bytes_packed_tensor_skips_list_expansion() {
    let mut types = TypeTable::new();
    let byte = types.bits(BitsWidth::B8);
    let bytes = MirType::semantic(types.array(byte));
    let element = types.sized_numeric(Primitive::Int, NumericWidth::UnsignedBits(6));
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
    let mut interner = Interner::new();
    let be = interner.intern("be");

    let object = lower_bytes_to_tensor(&types, &interner, bytes, tensor, be);
    assert!(names(
        &object,
        crate::abi::device::PACKED_TENSOR_FROM_PACKED_BYTES.name
    ));
    assert!(
        !names(&object, crate::abi::PACKED_BYTE_LIST_TO_LIST.name),
        "packed-int decode must not expand PackedByteList into a polymorphic List"
    );
    assert!(!names(
        &object,
        crate::abi::device::PACKED_TENSOR_FROM_BYTES.name
    ));
}

#[test]
fn packed_bytes_record_tensor_skips_list_expansion() {
    let mut types = TypeTable::new();
    let byte = types.bits(BitsWidth::B8);
    let bytes = MirType::semantic(types.array(byte));
    let row = types.intern(Type::Struct(radix_types::DefId(7001)));
    let extent = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let tensor = MirType::semantic(types.intern(Type::Tensor(row, shape)));
    let mut interner = Interner::new();
    let le = interner.intern("le");

    let object = lower_bytes_to_tensor(&types, &interner, bytes, tensor, le);
    assert!(names(
        &object,
        crate::abi::device::TENSOR_FROM_RECORD_PACKED_BYTES.name
    ));
    assert!(
        !names(&object, crate::abi::PACKED_BYTE_LIST_TO_LIST.name),
        "record decode must not expand PackedByteList into a polymorphic List"
    );
    assert!(!names(
        &object,
        crate::abi::device::TENSOR_FROM_RECORD_BYTES.name
    ));
}
