//! Extrema and narrow-store checked fast paths.

use super::*;

#[test]
fn extrema_in_fused_store_keep_exact_cold_replay() {
    let types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    for (input, op, expected) in [
        (10, radix_mir::MirCollectionOp::Minimum, 11),
        (10, radix_mir::MirCollectionOp::Maximum, 20),
        (i64::MAX, radix_mir::MirCollectionOp::Minimum, 20),
    ] {
        let (value, ir) = run_single_i64(
            &types,
            &interner,
            vec![local(0, int)],
            vec![temp(0, int), temp(1, int), temp(2, int)],
            vec![
                assign_stmt(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(input))),
                    int,
                ),
                assign_stmt(
                    MirPlace::temp(MirTempId(0)),
                    1,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(1)),
                    },
                    int,
                ),
                MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(MirTempId(1))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(op),
                            args: vec![
                                MirOperand::Temp(MirTempId(0)),
                                MirOperand::Constant(MirConstant::Int(20)),
                            ],
                            return_ty: int,
                        },
                    },
                    span: Span::default(),
                },
                store_convert_stmt(
                    MirPlace::temp(MirTempId(2)),
                    MirOperand::Temp(MirTempId(1)),
                    int,
                    None,
                ),
            ],
            MirOperand::Temp(MirTempId(2)),
        );
        assert_eq!(value, expected);
        assert!(
            ir[0].contains("sadd_overflow"),
            "no fused addition: {}",
            ir[0]
        );
        assert!(ir[0].contains("cold"), "no exact cold replay: {}", ir[0]);
    }
}

#[test]
fn narrow_store_fuses_only_after_checking_destination_bounds() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let narrow = MirType::semantic(types.intern(radix_types::Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::I8,
    )));
    let mut store = store_convert_stmt(
        MirPlace::temp(MirTempId(1)),
        MirOperand::Temp(MirTempId(0)),
        int,
        None,
    );
    if let MirStatementKind::RuntimeCall { call, .. } = &mut store.kind {
        call.return_ty = narrow;
        if let MirIntrinsic::Convert(conversion) = &mut call.intrinsic {
            conversion.target_ty = narrow;
        }
    }
    for input in [-129, 126] {
        let (result, ir) = run_single_i64(
            &types,
            &interner,
            vec![local(0, int)],
            vec![temp(0, int), temp(1, narrow)],
            vec![
                assign_stmt(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(input))),
                    int,
                ),
                assign_stmt(
                    MirPlace::temp(MirTempId(0)),
                    1,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        rhs: MirOperand::Constant(MirConstant::Int(1)),
                    },
                    int,
                ),
                store.clone(),
            ],
            MirOperand::Temp(MirTempId(1)),
        );
        assert_eq!(result, input + 1);
        assert!(
            ir[0].contains("sadd_overflow"),
            "no fused arithmetic: {}",
            ir[0]
        );
        assert!(ir[0].contains("-128"), "missing lower bound: {}", ir[0]);
        assert!(ir[0].contains("127"), "missing upper bound: {}", ir[0]);
        assert!(ir[0].contains("cold"), "no exact replay: {}", ir[0]);
    }
}
