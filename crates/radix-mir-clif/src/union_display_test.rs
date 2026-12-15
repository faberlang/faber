use super::*;

#[test]
fn union_sink_uses_fault_aware_renderer_but_optional_keeps_its_renderer() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let union = MirType::semantic(types.intern(Type::Union(vec![text, number])));
    let optional = MirType::semantic(types.intern(Type::Option(text)));
    let vacuum = ty(&types, Primitive::Void);
    let handle = conversation_handle(&mut types);
    let view = directional_view(&mut types, radix_hir::DefId(902));
    let mut interner = Interner::new();
    let template = interner.intern("§\n");
    let route = interner.intern("consolum:dic");
    let program = single_function(FunctionShape {
        params: vec![],
        locals: vec![
            local(0, union),
            local(1, optional),
            local(2, view),
            local(3, MirType::semantic(text)),
            local(4, handle),
        ],
        temps: vec![],
        statements: console_sink_open(route, handle, view, 4, 2)
            .into_iter()
            .chain((0..2).flat_map(|id| {
                [
                    runtime_call(
                        MirIntrinsic::FormatString { template },
                        vec![MirOperand::Place(MirPlace::local(MirLocalId(id)))],
                        Some(MirPlace::local(MirLocalId(3))),
                        MirType::semantic(text),
                    ),
                    runtime_call(
                        MirIntrinsic::Channel(MirSermoOp::Send),
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                            MirOperand::Place(MirPlace::local(MirLocalId(3))),
                        ],
                        None,
                        vacuum,
                    ),
                ]
            }))
            .collect(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let bytes = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("union and optional print lower")
    .bytes;
    for symbol in [
        crate::abi::TEXT_FROM_UNION.name,
        crate::abi::TEXT_FROM_OPT.name,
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
