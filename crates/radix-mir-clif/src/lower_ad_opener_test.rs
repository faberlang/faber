use super::*;

#[test]
fn conversation_lower_open_and_set_opener_emit_runtime_calls() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let number = ty(&types, Primitive::Int);
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let route = interner.intern("tempus:monotonicum");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle), local(1, number)],
        temps: Vec::new(),
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            runtime_call(
                MirIntrinsic::ChannelSetOpener,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Constant(MirConstant::Int(0)),
                ],
                None,
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("the sync scalar conversation lowers");

    for name in [
        "__faber_clif_v1_sermo_open",
        "__faber_clif_v1_sermo_set_opener_i64",
    ] {
        let named = object
            .bytes
            .windows(name.len())
            .any(|window| window == name.as_bytes());
        assert!(named, "the object names {name}");
    }
}

#[test]
fn conversation_fixed_width_opener_boxes_through_valor_before_set_opener() {
    let mut types = TypeTable::new();
    let handle = conversation_handle(&mut types);
    let number = ty(&types, Primitive::Int);
    let valor = ty(&types, Primitive::Value);
    let vacuum = ty(&types, Primitive::Void);
    let mut interner = Interner::new();
    let route = interner.intern("numeri:verifica");
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, handle)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: valor,
            span: sample_span(),
        }],
        statements: vec![
            runtime_call(
                MirIntrinsic::ChannelOpen,
                vec![MirOperand::Constant(MirConstant::String(route))],
                Some(MirPlace::local(MirLocalId(0))),
                handle,
            ),
            // The route lowering emits this conversion for a fixed-width integer opener:
            // the untyped constant's plain-number carrier is the declared source, and the
            // boxed valor temp is what the set-opener call receives.
            runtime_call(
                MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: number,
                    target_ty: valor,
                    params: Vec::new(),
                    recovery: None,
                    recovery_block: None,
                    struct_defaults: Vec::new(),
                }),
                vec![MirOperand::Constant(MirConstant::Int(2))],
                Some(MirPlace::temp(MirTempId(0))),
                valor,
            ),
            runtime_call(
                MirIntrinsic::ChannelSetOpener,
                vec![
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Temp(MirTempId(0)),
                ],
                None,
                vacuum,
            ),
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });

    let object = emit_program(
        &program,
        &types,
        &interner,
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("the boxed fixed-width conversation opener lowers");

    for name in [
        "__faber_clif_v1_sermo_open",
        "__faber_clif_v1_dyn_box",
        "__faber_clif_v1_sermo_set_opener_valor",
    ] {
        let named = object
            .bytes
            .windows(name.len())
            .any(|window| window == name.as_bytes());
        assert!(named, "the object names {name}");
    }
}

#[test]
fn conversation_signed_widths_materialize_with_region_recovery() {
    for width in [
        NumericWidth::I8,
        NumericWidth::I16,
        NumericWidth::I32,
        NumericWidth::I64,
    ] {
        let mut types = TypeTable::new();
        let target = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let (program, types, interner) = region_recovery_program(target, types);
        let verdict = crate::capability::classify_with_types(&program, &types);
        assert!(verdict.is_capable(), "{width:?}: {verdict:?}");
        let object = emit_program(
            &program,
            &types,
            &interner,
            Some(MirFunctionId(0)),
            ["true", "false", "none", "tuple"].map(str::to_owned),
            &StructMeta::default(),
        )
        .expect("fixed-width conversation with recovery lowers");
        for name in [
            "__faber_clif_v1_sermo_materialize_integer",
            "__faber_clif_v1_sermo_integer_status",
            "__faber_clif_v1_sermo_failed",
        ] {
            assert!(
                object
                    .bytes
                    .windows(name.len())
                    .any(|bytes| bytes == name.as_bytes()),
                "{width:?}: {name}"
            );
        }
    }
    let mut types = TypeTable::new();
    let target = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U32));
    let (program, types, _) = region_recovery_program(target, types);
    assert!(
        !crate::capability::classify_with_types(&program, &types).is_capable(),
        "unsigned materialization stays refused"
    );
}
