//! Regression tests for modular-u64 parameter and call-frame behavior.

use crate::*;

#[test]
fn mutable_wrapping_u64_parameters_keep_type_facts_for_routed_division() {
    use crate::host::BufferHost;
    use radix_lexer::Interner;
    use radix_mir::{
        MirLocal, MirParam, MirParamMode, MirStatement, MirStatementKind, MirTerminator, MirValue,
        MirValueKind,
    };
    use radix_types::{NumericWidth, Type, TypeTable};

    let mut types = TypeTable::new();
    let wrapping = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U64)));
    let plain_u64 = MirType::semantic(types.intern(Type::SizedNumeric(
        radix_types::Primitive::Numerus,
        NumericWidth::U64,
    )));
    let vacuum = MirType::semantic(types.primitive(radix_types::Primitive::Vacuum));
    let span = Span::default();
    let program = MirProgram {
        functions: vec![
            MirFunction {
                id: MirFunctionId(0),
                source: None,
                name: None,
                params: vec![],
                locals: vec![MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: wrapping,
                    mutable: true,
                    span,
                }],
                temps: vec![],
                blocks: vec![],
                return_ty: vacuum,
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            },
            MirFunction {
                id: MirFunctionId(1),
                source: None,
                name: None,
                params: vec![
                    MirParam {
                        local: MirLocalId(1),
                        name: None,
                        ty: wrapping,
                        mode: MirParamMode::MutRef,
                        span,
                    },
                    MirParam {
                        local: MirLocalId(2),
                        name: None,
                        ty: wrapping,
                        mode: MirParamMode::Owned,
                        span,
                    },
                ],
                // The explicit operation tag carries the word origin even when parameter
                // operands are supplied through active call frames.
                locals: vec![],
                temps: vec![],
                blocks: vec![MirBlock {
                    id: MirBlockId(0),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(1)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::DivWord(NumericWidth::U64),
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                    rhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                },
                                ty: plain_u64,
                                span,
                            },
                        },
                        span,
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span,
                    },
                    span,
                }],
                return_ty: vacuum,
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span,
            },
        ],
    };
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner
        .frames
        .last_mut()
        .expect("caller frame")
        .seed_local(MirLocalId(0), Value::UInt(u64::MAX - 15));

    let result = runner.invoke_call(
        &MirCallee::Function(MirFunctionId(1)),
        &[
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::UInt(0)),
        ],
        span,
    );
    let Err(error) = result else {
        panic!("a zero divisor from wrapping<u64> parameters must trap");
    };
    assert_eq!(error.issue, "modular_division_by_zero");
}

#[test]
fn projected_wrapping_u64_fields_keep_modular_zero_division_errors() {
    use crate::host::BufferHost;
    use handroll::FxHashMap;
    use radix_hir::DefId;
    use radix_lexer::Symbol;
    use radix_mir::{MirLocal, MirProjection};
    use radix_types::{Primitive, Type};
    use std::cell::RefCell;
    use std::rc::Rc;

    let mut types = TypeTable::new();
    let wrapping = MirType::semantic(types.intern(Type::ModularWord(NumericWidth::U64)));
    let plain_int = MirType::semantic(types.primitive(Primitive::Numerus));
    let record_def = DefId(2);
    let record_ty = MirType::semantic(types.intern(Type::Struct(record_def)));
    let span = Span::default();
    let mut interner = Interner::new();
    let numerator = interner.intern("numerator");
    let divisor = interner.intern("divisor");
    let mut context = MirValidationContext::new(&types);
    context.struct_fields.insert(
        record_def,
        FxHashMap::from_iter([(numerator, wrapping), (divisor, wrapping)]),
    );
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                name: None,
                ty: record_ty,
                mutable: false,
                span,
            }],
            temps: vec![],
            blocks: vec![],
            return_ty: plain_int,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        }],
    };
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner.frames.last_mut().expect("record frame").seed_local(
        MirLocalId(0),
        Value::Struct(
            record_def,
            Rc::new(RefCell::new(FxHashMap::from_iter([
                (numerator, Value::UInt(1)),
                (divisor, Value::UInt(0)),
            ]))),
        ),
    );

    let projected = |field: Symbol| {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![MirProjection::Field(field)],
        })
    };
    for op in [
        MirBinOp::DivWord(NumericWidth::U64),
        MirBinOp::ModWord(NumericWidth::U64),
    ] {
        let error = runner
            .eval_binop(
                op,
                &projected(numerator),
                &projected(divisor),
                plain_int,
                span,
            )
            .expect_err("projected wrapping fields must trap on a zero divisor");
        assert_eq!(error.issue, "modular_division_by_zero", "{op:?}");
    }
}
