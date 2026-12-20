//! Complex tensor byte codec lowering on the native backend.

use super::*;

#[test]
fn complex_tensor_bytes_lower() {
    let mut types = TypeTable::new();
    let shape = types.intern_index(IndexExpr::Literal(1));
    let float = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let complex = types.complex(float);
    let tensor = MirType::semantic(types.intern(Type::Tensor(complex, shape)));
    let byte = types.bits(BitsWidth::B8);
    let bytes = MirType::semantic(types.array(byte));
    let mut interner = Interner::new();
    let le = interner.intern("le");
    for (source, target) in [(bytes, tensor), (tensor, bytes)] {
        let mut program = single_function(FunctionShape {
            params: vec![MirParam {
                local: MirLocalId(0),
                name: None,
                ty: source,
                mode: MirParamMode::Owned,
                span: sample_span(),
            }],
            locals: vec![local(0, source), local(1, target)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: source,
                    target_ty: target,
                    params: vec![le],
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                Some(MirPlace::local(MirLocalId(1))),
                target,
            )],
            terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                MirLocalId(1),
            )))),
            return_ty: target,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        // The entry body is the conversion itself: an entry function takes no parameters, so the
        // operand is its own local and the byte route is exercised in the reachable body.
        program.functions[0].params.clear();
        program.functions[0].return_ty = ty(&types, Primitive::Void);
        program.functions[0].blocks[0].terminator.kind = MirTerminatorKind::Return(None);
        let structs = StructMeta::default();
        let input = ProgramInput {
            structs: &structs,
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        lower_program(&input).expect("complex tensor byte conversion lowers");
        let route = crate::capability::DeviceRoute::default();
        let verdict = crate::capability::classify_with_types_and_device(&program, &types, &route);
        assert!(verdict.is_capable(), "{verdict:?}");
    }
}

/// Narrow byte-aligned components (`f16`, `bf16`) ride the same complex list codecs: the
/// declared format crosses as the codec's packed-format argument, so no new runtime symbol
/// is needed.
#[test]
fn narrow_complex_tensor_bytes_lower() {
    for width in [NumericWidth::F16, NumericWidth::BF16] {
        let mut types = TypeTable::new();
        let shape = types.intern_index(IndexExpr::Literal(2));
        let float = types.sized_numeric(Primitive::Float, width);
        let complex = types.complex(float);
        let tensor = MirType::semantic(types.intern(Type::Tensor(complex, shape)));
        let byte = types.bits(BitsWidth::B8);
        let bytes = MirType::semantic(types.array(byte));
        let mut interner = Interner::new();
        let le = interner.intern("le");
        for (source, target, symbol) in [
            (
                bytes,
                tensor,
                crate::abi::COMPLEX_LIST_FROM_PACKED_BYTES.name,
            ),
            (tensor, bytes, crate::abi::COMPLEX_LIST_TO_PACKED_BYTES.name),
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
                        params: vec![le],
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
            let structs = StructMeta::default();
            let input = ProgramInput {
                structs: &structs,
                program: &program,
                types: &types,
                interner: &interner,
                entry: Some(MirFunctionId(0)),
                tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
                cli_help: None,
                device: None,
            };
            let object = lower_program(&input)
                .unwrap_or_else(|error| panic!("{width:?} {source:?}: {error:?}"));
            assert!(names(&object, symbol), "{width:?}: missing {symbol}");
        }
    }
}

/// Formats without a complex ABI carrier retain the named refusal in both directions.
#[test]
fn unsupported_complex_tensor_bytes_decline_by_name() {
    for format in [
        radix_types::FloatFormat::new(true, 4, 7).unwrap(),
        radix_types::FloatFormat::new(true, 7, 16).unwrap(),
    ] {
        let mut types = TypeTable::new();
        let shape = types.intern_index(IndexExpr::Literal(1));
        let float = types.sized_numeric(Primitive::Float, NumericWidth::FloatBits(format));
        let complex = types.complex(float);
        let tensor = MirType::semantic(types.intern(Type::Tensor(complex, shape)));
        let byte = types.bits(BitsWidth::B8);
        let bytes = MirType::semantic(types.array(byte));
        let mut interner = Interner::new();
        let le = interner.intern("le");
        for (source, target) in [(tensor, bytes), (bytes, tensor)] {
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
                        params: vec![le],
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
            let structs = StructMeta::default();
            let input = ProgramInput {
                structs: &structs,
                program: &program,
                types: &types,
                interner: &interner,
                entry: Some(MirFunctionId(0)),
                tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
                cli_help: None,
                device: None,
            };
            let error =
                lower_program(&input).expect_err("unsupported complex tensor bytes must decline");
            assert_eq!(
                error.slug,
                Some("clif_complex_tensor_bytes_not_yet"),
                "{format:?}"
            );
        }
    }
}
