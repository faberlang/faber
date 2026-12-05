//! Exact arithmetic feeding a wrapping store must retain its overflow checks.
use super::*;

#[test]
fn wrapping_store_region_keeps_checked_product() {
    let mut types = TypeTable::new();
    let word = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U64)));
    let number = ty(&types, Primitive::Int);
    let program = single_function(FunctionShape {
        params: vec![],
        locals: vec![local(0, word), local(1, word)],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: number,
            span: sample_span(),
        }],
        statements: vec![
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(0)),
                    value: MirValue {
                        id: MirValueId(2),
                        kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::UInt(
                            u64::MAX,
                        ))),
                        ty: word,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::temp(MirTempId(0)),
                    value: MirValue {
                        id: MirValueId(0),
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Mul,
                            lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                            rhs: MirOperand::Constant(MirConstant::UInt(u64::MAX)),
                        },
                        ty: number,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
            MirStatement {
                kind: MirStatementKind::Assign {
                    place: MirPlace::local(MirLocalId(1)),
                    value: MirValue {
                        id: MirValueId(1),
                        kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
                        ty: word,
                        span: sample_span(),
                    },
                },
                span: sample_span(),
            },
        ],
        terminator: MirTerminatorKind::Return(None),
        return_ty: ty(&types, Primitive::Void),
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let regions = radix_mir::wrapping_store_regions(&program.functions[0], &types);
    assert_eq!(
        regions.len(),
        1,
        "fixture must exercise the store-region path"
    );
    assert_eq!(regions[0].temps, vec![MirTempId(0)]);
    let object = emit_program(
        &program,
        &types,
        &Interner::new(),
        Some(MirFunctionId(0)),
        ["true", "false", "none", "tuple"].map(str::to_owned),
        &StructMeta::default(),
    )
    .expect("wrapping store lowers");
    assert!(
        names(&object.bytes, crate::abi::WIDE_MUL.name),
        "exact multiplication must retain its checked wide path"
    );
}
