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

#[test]
fn narrow_widening_conversion_fuses_before_arithmetic_store() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let wide =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    for (width, input, intermediate) in [
        (NumericWidth::I8, -128, wide),
        (NumericWidth::U32, 4_294_967_295, wide),
        (NumericWidth::U64, 5, wide),
        (NumericWidth::I8, -128, int),
        (NumericWidth::U32, 4_294_967_295, int),
    ] {
        let source = MirType::semantic(types.sized_numeric(Primitive::Int, width));
        let mut conversion = store_convert_stmt(
            MirPlace::temp(MirTempId(0)),
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            source,
            None,
        );
        if let MirStatementKind::RuntimeCall { call, .. } = &mut conversion.kind {
            call.return_ty = intermediate;
            if let MirIntrinsic::Convert(convert) = &mut call.intrinsic {
                convert.store = None;
                convert.flavor = MirConversionFlavor::Cast;
                convert.target_ty = intermediate;
            }
        }
        let mut store = store_convert_stmt(
            MirPlace::temp(MirTempId(2)),
            MirOperand::Temp(MirTempId(1)),
            int,
            None,
        );
        if let MirStatementKind::RuntimeCall { call, .. } = &mut store.kind
            && let MirIntrinsic::Convert(convert) = &mut call.intrinsic
        {
            convert.source_ty = wide;
        }
        let (result, ir) = run_single_i64(
            &types,
            &interner,
            vec![local(0, source)],
            vec![temp(0, intermediate), temp(1, wide), temp(2, int)],
            vec![
                assign_stmt(
                    MirPlace::local(MirLocalId(0)),
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(input))),
                    source,
                ),
                conversion,
                assign_stmt(
                    MirPlace::temp(MirTempId(1)),
                    1,
                    MirValueKind::Binary {
                        op: MirBinOp::Add,
                        lhs: MirOperand::Temp(MirTempId(0)),
                        rhs: MirOperand::Constant(MirConstant::Int(1)),
                    },
                    wide,
                ),
                store,
            ],
            MirOperand::Temp(MirTempId(2)),
        );
        assert_eq!(result, input + 1);
        let hot = ir[0].split("block1 cold:").next().unwrap();
        assert!(hot.contains("sadd_overflow"), "{hot}");
        if width == NumericWidth::U64 {
            assert!(
                hot.contains("icmp slt"),
                "missing unsigned upper-half guard: {hot}"
            );
        }
        assert_eq!(
            hot.matches("call ").count(),
            1,
            "only the function boundary call is allowed: {hot}"
        );
    }
}
