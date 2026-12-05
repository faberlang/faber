//! Packed word conversion lowering boundaries.

use super::*;

#[test]
fn packed_words_emit_bridge_and_failure_symbols() {
    let mut types = TypeTable::new();
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    let word = types.bits(BitsWidth::B32);
    let words = MirType::semantic(types.array(word));
    for width in [NumericWidth::UnsignedBits(3), NumericWidth::SignedBits(63)] {
        let element = types.sized_numeric(Primitive::Int, width);
        let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
        for (source, target, symbol) in [
            (
                tensor,
                words,
                crate::abi::device::PACKED_TENSOR_TO_WORDS.name,
            ),
            (
                words,
                tensor,
                crate::abi::device::PACKED_TENSOR_FROM_WORDS.name,
            ),
        ] {
            let program = single_function(FunctionShape {
                params: Vec::new(),
                locals: vec![local(0, source), local(1, target)],
                temps: Vec::new(),
                statements: vec![runtime_call(
                    MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: source,
                        target_ty: target,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(1))),
                    target,
                )],
                terminator: MirTerminatorKind::Return(None),
                return_ty: ty(&types, Primitive::Void),
                error_ty: None,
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
            let object = lower_program(&input).expect("word conversion lowers");
            assert!(names(&object, symbol), "missing {symbol}");
            if source == words {
                assert!(names(&object, crate::abi::TRAP_CONVERSION_FAULT.name));
            }
        }
    }
}

#[test]
fn packed_element_flat_pair_emits_bridge_calls() {
    let mut types = TypeTable::new();
    let extent = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent]));
    for width in [NumericWidth::UnsignedBits(3), NumericWidth::SignedBits(63)] {
        let element = types.sized_numeric(Primitive::Int, width);
        let tensor = MirType::semantic(types.intern(Type::Tensor(element, shape)));
        let list = MirType::semantic(types.array(element));
        for (source, target, symbol) in [
            (tensor, list, crate::abi::device::TENSOR_FLATTEN.name),
            (list, tensor, crate::abi::device::TENSOR_FROM_FLAT.name),
        ] {
            let program = single_function(FunctionShape {
                params: Vec::new(),
                locals: vec![local(0, source), local(1, target)],
                temps: Vec::new(),
                statements: vec![runtime_call(
                    MirIntrinsic::Convert(MirConversion {
                        store: None,
                        flavor: MirConversionFlavor::Runtime,
                        source_ty: source,
                        target_ty: target,
                        params: Vec::new(),
                        recovery: None,
                        recovery_block: None,
                        struct_defaults: Vec::new(),
                    }),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(1))),
                    target,
                )],
                terminator: MirTerminatorKind::Return(None),
                return_ty: ty(&types, Primitive::Void),
                error_ty: None,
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
            let object = lower_program(&input).expect("flat conversion lowers");
            assert!(names(&object, symbol), "missing {symbol}");
        }
    }
}
