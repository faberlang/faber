use super::*;

/// Narrowing keeps the open-data handle rather than unconditionally reading its payload.
/// JSON recognizes its boxed-null marker; ordinary value keeps its original carrier.
#[test]
fn optional_json_unwrap_keeps_the_open_data_handle() {
    for primitive in [Primitive::Json, Primitive::Value] {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let json = ty(&types, primitive);
        let optional_json = MirType::semantic(types.option(json.semantic_id()));
        let vacuum = ty(&types, Primitive::Void);
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, optional_json), local(1, json)],
            temps: Vec::new(),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Option(MirOptionOp::Unwrap {
                            value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            mode: MirOptionUnwrapMode::Assume,
                        }),
                        ty: json,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            }],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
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

        let bytes = lower_program(&input).expect("optional json unwrap lowers");
        assert!(
            !has_symbol(&bytes, crate::abi::OPT_BITS.name),
            "an optional open-data unwrap must not import {}",
            crate::abi::OPT_BITS.name
        );
        assert_eq!(
            has_symbol(&bytes, crate::abi::OPT_BITS_OR.name),
            primitive == Primitive::Json
        );
        assert_eq!(
            has_symbol(&bytes, crate::abi::UNION_HAS_TAG.name),
            primitive == Primitive::Json
        );
    }
}

/// JSON boxes only its null marker, while ordinary value keeps the existing carrier.
#[test]
fn optional_json_some_keeps_the_open_data_handle() {
    for primitive in [Primitive::Json, Primitive::Value] {
        let mut types = TypeTable::new();
        let interner = Interner::new();
        let json = ty(&types, primitive);
        let optional_json = MirType::semantic(types.option(json.semantic_id()));
        let vacuum = ty(&types, Primitive::Void);
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, json), local(1, optional_json)],
            temps: Vec::new(),
            statements: vec![MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Option(MirOptionOp::Some(MirOperand::Place(
                            MirPlace::local(MirLocalId(0)),
                        ))),
                        ty: optional_json,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            }],
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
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

        let bytes = lower_program(&input).expect("optional json some lowers");
        assert_eq!(
            has_symbol(&bytes, crate::abi::OPT_SOME.name),
            primitive == Primitive::Json
        );
    }
}

/// Symbol-table names are terminated; a prefix (such as opt_bits_or) is not opt_bits.
fn has_symbol(bytes: &[u8], name: &str) -> bool {
    let mut terminated = name.as_bytes().to_vec();
    terminated.push(0);
    bytes
        .windows(terminated.len())
        .any(|window| window == terminated)
}
