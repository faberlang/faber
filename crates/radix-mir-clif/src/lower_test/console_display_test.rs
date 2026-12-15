use super::*;

#[test]
fn record_print_imports_fault_renderer_and_ordinary_fallback() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let template = interner.intern("§\n");
    let owner = radix_hir::DefId(900);
    let variant = radix_hir::DefId(901);
    let record = MirType::semantic(types.intern(Type::Enum(owner)));
    let vacuum = ty(&types, Primitive::Void);
    let text = ty(&types, Primitive::String);
    let handle = conversation_handle(&mut types);
    let route = interner.intern("consolum:dic");
    let view = directional_view(&mut types, radix_hir::DefId(902));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, record),
            local(1, view),
            local(2, text),
            local(3, handle),
        ],
        temps: Vec::new(),
        statements: [
            console_sink_open(route, handle, view, 3, 1),
            vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::EnumVariant(variant),
                            ty: record,
                            fields: MirAggregateFields::Named(Vec::new()),
                        },
                    },
                    span: sample_span(),
                },
                runtime_call(
                    MirIntrinsic::FormatString { template },
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(2))),
                    text,
                ),
                runtime_call(
                    MirIntrinsic::Channel(MirSermoOp::Send),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    ],
                    None,
                    vacuum,
                ),
            ],
        ]
        .concat(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut structs = StructMeta::default();
    structs.names.insert(variant, "A.One".to_owned());
    structs.enum_variants.insert(owner, vec![variant]);
    let bytes = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &structs,
    )
    .expect("record print lowers")
    .bytes;
    for symbol in [
        crate::abi::FAULT_RECORD_TEXT.name,
        crate::abi::TEXT_FROM_RECORD.name,
        crate::abi::SERMO_SEND.name,
    ] {
        assert!(
            bytes
                .windows(symbol.len())
                .any(|part| part == symbol.as_bytes()),
            "missing {symbol}"
        );
    }
}

#[test]
fn tuple_print_uses_element_typed_rendering() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let number = ty(&types, Primitive::Int);
    let text = ty(&types, Primitive::String);
    let tuple = MirType::semantic(
        types.intern(Type::Tuple(vec![number.semantic_id(), text.semantic_id()])),
    );
    let text_literal = interner.intern("hello");
    let template = interner.intern("§\n");
    let vacuum = ty(&types, Primitive::Void);
    let handle = conversation_handle(&mut types);
    let route = interner.intern("consolum:dic");
    let view = directional_view(&mut types, radix_hir::DefId(902));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, tuple),
            local(1, view),
            local(2, text),
            local(3, handle),
        ],
        temps: Vec::new(),
        statements: [
            console_sink_open(route, handle, view, 3, 1),
            vec![
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(0)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: tuple,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    7,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(
                                    MirConstant::String(text_literal),
                                )),
                            ]),
                        },
                    },
                    span: sample_span(),
                },
                runtime_call(
                    MirIntrinsic::FormatString { template },
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(2))),
                    text,
                ),
                runtime_call(
                    MirIntrinsic::Channel(MirSermoOp::Send),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    ],
                    None,
                    vacuum,
                ),
            ],
        ]
        .concat(),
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

    let bytes = lower_program(&input).expect("typed tuple display lowers");
    for symbol in [
        crate::abi::TEXT_TUPLE_PREFIX.name,
        crate::abi::TEXT_DEBUG.name,
        crate::abi::TEXT_CONCAT.name,
        crate::abi::SERMO_SEND.name,
    ] {
        assert!(
            bytes
                .windows(symbol.len())
                .any(|window| window == symbol.as_bytes()),
            "tuple display should import {symbol}"
        );
    }
    // The typed prefix must come from the runtime token table, not a baked literal of the
    // ProgramInput tuple word — otherwise shared multi-entry helpers would ignore later shims.
    assert!(
        !bytes
            .windows(b"tuple [".len())
            .any(|window| window == b"tuple ["),
        "tuple display must not bake the tuple prefix into the object"
    );
}
