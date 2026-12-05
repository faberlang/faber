//! Representation and policy-emission invariants for static ranged integers.
use super::*;

#[test]
fn ranged_u64_representation_and_stores() {
    let mut types = TypeTable::new();
    let mut cells = Vec::new();
    let mut statements = Vec::new();
    let mut local_id = 0;
    for policy in [
        IntPolicy::Trapping,
        IntPolicy::Saturating,
        IntPolicy::Wrapping,
    ] {
        for (lo, hi) in [
            (0, i128::from(u64::MAX)),
            (i128::from(i64::MAX) + 1, i128::from(u64::MAX)),
            (1, i128::from(i64::MAX)),
        ] {
            let cell = MirType::semantic(types.ranged_int(policy, NumericWidth::U64, lo, hi));
            assert!(matches!(super::super::rep_of(&types, cell), Ok(Rep::Int)));
            cells.push(local(local_id, cell));
            statements.push(non_native_store_statement(
                &mut types,
                cell,
                MirLocalId(local_id),
                radix_hir::HirStoreKind::Declaration,
                None,
                1,
            ));
            local_id += 1;
        }
    }
    // Folded policy stores arrive as a typed assignment, not a store intrinsic.
    let folded = MirType::semantic(types.ranged_int(
        IntPolicy::Saturating,
        NumericWidth::U64,
        i128::from(i64::MAX) + 1,
        i128::from(u64::MAX),
    ));
    cells.push(local(local_id, folded));
    statements.push(MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(local_id)),
            value: MirValue {
                id: MirValueId(100),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(u64::MAX))),
                ty: folded,
                span: sample_span(),
            },
        },
        span: sample_span(),
    });
    local_id += 1;
    let signed = MirType::semantic(types.ranged_int(IntPolicy::Trapping, NumericWidth::I32, -2, 2));
    assert!(matches!(super::super::rep_of(&types, signed), Ok(Rep::Int)));
    cells.push(local(local_id, signed));
    let program = single_function(FunctionShape {
        params: vec![],
        locals: cells,
        temps: vec![],
        statements,
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let verdict = crate::capability::classify_with_types(&program, &types);
    assert!(verdict.is_capable(), "{verdict:?}");
    emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("ranged stores lower");
}

#[test]
fn ranged_u64_admission_preserves_other_range_refusals() {
    use super::super::supported_static_int_range as supported;
    assert!(supported(NumericWidth::U64, 0, i128::from(u64::MAX)));
    assert!(supported(
        NumericWidth::U64,
        i128::from(i64::MAX) + 1,
        i128::from(u64::MAX)
    ));
    assert!(supported(NumericWidth::I32, -2, 2));
    assert!(!supported(
        NumericWidth::I64,
        i128::from(i64::MIN),
        i128::from(i64::MAX)
    ));
    assert!(!supported(NumericWidth::U64, 0, i128::from(u64::MAX) + 1));
}

#[test]
fn ranged_u64_cell_tags_keep_unsigned_patterns() {
    let mut types = TypeTable::new();
    let high = types.ranged_int(
        IntPolicy::Trapping,
        NumericWidth::U64,
        1,
        i128::from(u64::MAX),
    );
    let alias = types.intern(Type::Alias(radix_hir::DefId(123), high));
    let signed = types.ranged_int(IntPolicy::Trapping, NumericWidth::I32, -2, 2);
    for (ty, expected) in [
        (high, crate::abi::TAG_U64),
        (alias, crate::abi::TAG_U64),
        (signed, crate::abi::TAG_INT),
    ] {
        assert_eq!(
            super::super::FunctionLower::cell_tag(&types, Rep::Int, MirType::semantic(ty)).unwrap(),
            expected
        );
    }
}

#[test]
fn ranged_u64_list_sum_uses_unsigned_runtime() {
    let mut types = TypeTable::new();
    let item = types.ranged_int(
        IntPolicy::Trapping,
        NumericWidth::U64,
        1,
        i128::from(u64::MAX),
    );
    let list = MirType::semantic(types.array(item));
    let number = ty(&types, Primitive::Int);
    let program = single_function(FunctionShape {
        params: vec![],
        locals: vec![local(0, list), local(1, number)],
        temps: vec![],
        statements: vec![runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::Sum),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            Some(MirPlace::local(MirLocalId(1))),
            number,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("ranged sum lowers");
    assert!(names(&object.bytes, crate::abi::LIST_SUM_U64.name));
    assert!(!names(&object.bytes, crate::abi::LIST_SUM_I64.name));
}

#[test]
fn ranged_u64_list_sum_wide_uses_exact_runtime() {
    let mut types = TypeTable::new();
    let item = types.ranged_int(
        IntPolicy::Trapping,
        NumericWidth::U64,
        1,
        i128::from(u64::MAX),
    );
    let list = MirType::semantic(types.array(item));
    let number = ty(&types, Primitive::Int);
    let program = single_function(FunctionShape {
        params: vec![],
        locals: vec![local(0, list)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: number,
            span: sample_span(),
        }],
        statements: vec![runtime_call(
            MirIntrinsic::Collection(MirCollectionOp::Sum),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            Some(MirPlace::temp(MirTempId(0))),
            number,
        )],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let object = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("wide ranged sum lowers");
    assert!(names(&object.bytes, crate::abi::LIST_SUM_WIDE.name));
    assert!(!names(&object.bytes, crate::abi::LIST_SUM_U64.name));
}

#[test]
fn ranged_u64_explicit_numeric_conversion_remains_guarded() {
    let mut types = TypeTable::new();
    let ranged = types.ranged_int(
        IntPolicy::Trapping,
        NumericWidth::U64,
        1,
        i128::from(u64::MAX),
    );
    let signed = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    assert!(super::super::numeric_conversion(&types, ranged, signed).is_none());
    assert!(super::super::numeric_conversion(&types, signed, ranged).is_none());
}
