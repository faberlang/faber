//! Regression pins for the runner's compact wrapping-word and u32 bitwise paths.

use super::*;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirOperand, MirProgram,
    MirStatement, MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
    MirValidationContext, MirValue, MirValueId, MirValueKind,
};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

fn temp(id: u32, ty: TypeId) -> MirTemp {
    MirTemp {
        id: MirTempId(id),
        ty: MirType::semantic(ty),
        span: Span::default(),
    }
}

fn assign(id: u32, value_id: u32, kind: MirValueKind, ty: TypeId) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(id)),
            value: MirValue {
                id: MirValueId(value_id),
                kind,
                ty: MirType::semantic(ty),
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

fn function(ty: TypeId, statements: Vec<MirStatement>) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: (0..3).map(|id| temp(id, ty)).collect(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(2)))),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: MirType::semantic(ty),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    }
}

#[test]
fn modular_u32_xor_uses_the_prepared_fast_operation_and_keeps_ring_result() {
    let mut types = TypeTable::new();
    let word = types.intern(Type::ModularWord(NumericWidth::U32));
    let program = MirProgram {
        functions: vec![function(
            word,
            vec![
                assign(
                    0,
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(-1))),
                    word,
                ),
                assign(
                    1,
                    1,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0x123))),
                    word,
                ),
                assign(
                    2,
                    2,
                    MirValueKind::Binary {
                        op: MirBinOp::BitXor,
                        lhs: MirOperand::Temp(MirTempId(0)),
                        rhs: MirOperand::Temp(MirTempId(1)),
                    },
                    word,
                ),
            ],
        )],
    };
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);

    let block = runner
        .prepared
        .block_cache
        .get(&(MirFunctionId(0), MirBlockId(0)))
        .expect("prepared block");
    let fast = block.fast.as_ref().expect("decoded statement plan");
    assert!(matches!(
        &fast.plan[2],
        PlanSlot::Op(FastOp {
            kind: FastOpKind::ModularBinop {
                op: MirBinOp::BitXor,
                width: NumericWidth::U32,
                ..
            },
            ..
        })
    ));

    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner.run_until_depth(0);
    assert!(
        runner.errors.is_empty(),
        "unexpected errors: {:?}",
        runner.errors
    );
    assert_eq!(runner.return_value, Some(Value::Int(0xffff_fedc)));
}

#[test]
fn modular_carrier_narrowing_does_not_suppress_cast_lints() {
    let source = include_str!("../../radix-mir-values/src/value.rs");
    assert!(
        !source.contains(
            "#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]\nfn narrow_modular_carrier"
        ),
        "modular carrier narrowing must not locally suppress cast lints"
    );
}

#[test]
fn modular_reduction_matches_the_signed_and_unsigned_word_windows() {
    let widths = [
        NumericWidth::I8,
        NumericWidth::I16,
        NumericWidth::I32,
        NumericWidth::I64,
        NumericWidth::U8,
        NumericWidth::U16,
        NumericWidth::U32,
        NumericWidth::U64,
    ];
    let values = [i128::MIN, -1, 0, 1, i128::MAX];
    for width in widths {
        let (lo, hi) = width.integer_range().expect("integer width range");
        let modulus = hi - lo + 1;
        for value in values {
            let residue = value.rem_euclid(modulus);
            let expected = if residue > hi {
                residue - modulus
            } else {
                residue
            };
            assert_eq!(
                value::modular_word_reduce(value, width),
                expected,
                "width={width:?}, value={value}"
            );
        }
    }
}

#[test]
fn small_unsigned_u32_bitwise_results_match_the_general_exact_path() {
    let values = [0, 1, 0x7fff_ffff, 0xffff_ffff];
    let operations = [
        MirBinOp::BitAnd,
        MirBinOp::BitOr,
        MirBinOp::BitXor,
        MirBinOp::Shl,
        MirBinOp::Shr,
    ];
    let counts = [0, 1, 31, 32, 0xffff_ffff];
    for left in values {
        for op in operations {
            let rights: &[u32] = if matches!(op, MirBinOp::Shl | MirBinOp::Shr) {
                &counts
            } else {
                &values
            };
            for &right in rights {
                let lhs = Value::Int(i64::from(left));
                let rhs = Value::Int(i64::from(right));
                let expected =
                    exact_int::exact_int_binop(&lhs, &rhs, op, NumericWidth::U32, Span::default())
                        .expect("integer bitwise operation");
                let actual =
                    value::int_bitwise_binop(lhs, rhs, op, NumericWidth::U32, Span::default());
                assert_eq!(actual, expected, "{left:#x} {op:?} {right:#x}");
            }
        }
    }
}

#[test]
fn wrapping_u32_operations_preserve_native_ring_results() {
    let span = Span::default();
    let left = Value::Int(i64::from(u32::MAX));
    let one = Value::Int(1);
    assert_eq!(
        value::modular_word_numeric_binop(
            left.clone(),
            one.clone(),
            MirBinOp::Add,
            NumericWidth::U32,
            span,
        )
        .expect("wrapping addition"),
        Value::Int(0)
    );
    assert_eq!(
        value::modular_word_numeric_binop(
            left.clone(),
            one.clone(),
            MirBinOp::Mul,
            NumericWidth::U32,
            span,
        )
        .expect("wrapping multiplication"),
        Value::Int(i64::from(u32::MAX))
    );
    assert_eq!(
        value::modular_word_bitwise_binop(left, one, MirBinOp::BitXor, NumericWidth::U32, span,)
            .expect("wrapping xor"),
        Value::Int(i64::from(u32::MAX - 1))
    );
}

#[test]
fn exact_u32_bitwise_statement_uses_the_prepared_fast_operation() {
    let mut types = TypeTable::new();
    let exact = types.intern(Type::SizedNumeric(Primitive::Numerus, NumericWidth::U32));
    let program = MirProgram {
        functions: vec![function(
            exact,
            vec![
                assign(
                    0,
                    0,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0xf000_0000))),
                    exact,
                ),
                assign(
                    1,
                    1,
                    MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0x123))),
                    exact,
                ),
                assign(
                    2,
                    2,
                    MirValueKind::Binary {
                        op: MirBinOp::BitXor,
                        lhs: MirOperand::Temp(MirTempId(0)),
                        rhs: MirOperand::Temp(MirTempId(1)),
                    },
                    exact,
                ),
            ],
        )],
    };
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = crate::host::BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);

    let block = runner
        .prepared
        .block_cache
        .get(&(MirFunctionId(0), MirBlockId(0)))
        .expect("prepared block");
    let fast = block.fast.as_ref().expect("decoded statement plan");
    assert!(matches!(
        &fast.plan[2],
        PlanSlot::Op(FastOp {
            kind: FastOpKind::Binop {
                op: MirBinOp::BitXor,
                width: NumericWidth::U32,
                ..
            },
            ..
        })
    ));

    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner.run_until_depth(0);
    assert!(
        runner.errors.is_empty(),
        "unexpected errors: {:?}",
        runner.errors
    );
    assert_eq!(runner.return_value, Some(Value::Int(0xf000_0123)));
}
