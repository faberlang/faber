use super::*;

#[test]
fn union_print_uses_fault_aware_renderer_but_optional_keeps_its_renderer() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let number = types.primitive(Primitive::Int);
    let union = MirType::semantic(types.intern(Type::Union(vec![text, number])));
    let optional = MirType::semantic(types.intern(Type::Option(text)));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: vec![],
        locals: vec![local(0, union), local(1, optional)],
        temps: vec![],
        statements: (0..2)
            .map(|id| {
                runtime_call(
                    MirIntrinsic::Diagnostic(MirDiagnosticKind::Print),
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(id)))],
                    None,
                    vacuum,
                )
            })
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
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("union and optional print lower")
    .bytes;
    for symbol in [crate::abi::TEXT_FROM_UNION.name, crate::abi::PRINT_OPT.name] {
        assert!(
            bytes
                .windows(symbol.len())
                .any(|part| part == symbol.as_bytes()),
            "missing {symbol}"
        );
    }
}
