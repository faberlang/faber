use super::*;
use radix_mir::{
    MirBlock, MirBlockId, MirConversion, MirFunctionId, MirParam, MirParamMode, MirRuntimeCall,
    MirStatement, MirTempId, MirTerminator, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_types::{NumericWidth, Primitive, TypeTable};

#[test]
fn scan_term_admits_only_total_element_conversion_and_its_local_copy() {
    let mut types = TypeTable::new();
    let i32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let f32_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    let context = MirValidationContext::new(&types);
    let span = radix_lexer::Span::default();
    let param = |id, ty| MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode: MirParamMode::Owned,
        span,
    };
    let converted = MirPlace::temp(MirTempId(0));
    let local = MirPlace::local(MirLocalId(2));
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::Convert(MirConversion {
            store: None,
            flavor: MirConversionFlavor::Runtime,
            source_ty: i32_ty,
            target_ty: f32_ty,
            params: vec![],
            recovery: None,
            recovery_block: None,
            struct_defaults: vec![],
        }),
        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
        return_ty: f32_ty,
    };
    let mut function = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![param(0, i32_ty), param(1, i32_ty)],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            span,
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(converted),
                        call,
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: local.clone(),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                            ty: f32_ty,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Place(local))),
                span,
            },
        }],
        return_ty: f32_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };
    assert_eq!(
        term_conversion(&function, 1, &context),
        Some(Some((ScalarType::I32, ScalarType::F32)))
    );
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!()
    };
    let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
        panic!()
    };
    conversion.recovery = Some(MirOperand::Constant(MirConstant::Int(7)));
    assert_eq!(term_conversion(&function, 1, &context), None);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!()
    };
    let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
        panic!()
    };
    conversion.recovery = None;
    conversion.recovery_block = Some(MirBlockId(1));
    assert_eq!(term_conversion(&function, 1, &context), None);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!()
    };
    let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
        panic!()
    };
    conversion.recovery_block = None;
    call.args[0] = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    assert_eq!(term_conversion(&function, 1, &context), None);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!()
    };
    call.args[0] = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    let MirStatementKind::Assign { value, .. } = &mut function.blocks[0].statements[1].kind else {
        panic!()
    };
    value.kind = MirValueKind::Operand(MirOperand::Temp(MirTempId(1)));
    assert_eq!(term_conversion(&function, 1, &context), None);
    let MirStatementKind::Assign { value, .. } = &mut function.blocks[0].statements[1].kind else {
        panic!()
    };
    value.kind = MirValueKind::Operand(MirOperand::Temp(MirTempId(0)));
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[0].statements[0].kind
    else {
        panic!()
    };
    let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
        panic!()
    };
    conversion.target_ty = i32_ty;
    call.return_ty = i32_ty;
    assert_eq!(term_conversion(&function, 1, &context), Some(None));
    function.blocks[0].statements.pop();
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0))));
    assert_eq!(term_conversion(&function, 1, &context), Some(None));
    function.blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1))));
    assert_eq!(term_conversion(&function, 1, &context), None);
}
