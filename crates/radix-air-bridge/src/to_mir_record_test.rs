//! Structural AIR records lower to the MIR record aggregate kind.

use crate::{AirToMirContext, to_mir_program};
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirOriginRole,
    AirProgram, AirStructField, AirValueId,
};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_mir::{MirAggregateKind, MirStatementKind, MirValidationContext, validate_program};
use radix_types::{Primitive, TypeTable};

#[test]
fn air_record_lowers_to_valid_mir_record_aggregate() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let float = types.primitive(Primitive::Float);
    let mut interner = Interner::new();
    let count = interner.intern("count");
    let score = interner.intern("score");
    let record_ty = types.record([(count, integer), (score, float)]);
    let span = Span::new(0, 10);
    let record_value = AirValueId(2);
    let program = AirProgram {
        functions: vec![AirFunction {
            id: AirFunctionId(0),
            source: DefId(7),
            name: Symbol(0),
            params: Vec::new(),
            body: AirBlock::new(
                vec![
                    AirBinding {
                        value: AirValueId(0),
                        expr: AirExpr::Literal(AirLiteral::Int(3)),
                        ty: integer,
                        span,
                        role: AirOriginRole::Primal,
                    },
                    AirBinding {
                        value: AirValueId(1),
                        expr: AirExpr::Literal(AirLiteral::Float(1.5)),
                        ty: float,
                        span,
                        role: AirOriginRole::Primal,
                    },
                    AirBinding {
                        value: record_value,
                        expr: AirExpr::Record {
                            fields: vec![
                                AirStructField {
                                    name: count,
                                    value: AirValueId(0),
                                },
                                AirStructField {
                                    name: score,
                                    value: AirValueId(1),
                                },
                            ],
                        },
                        ty: record_ty,
                        span,
                        role: AirOriginRole::Primal,
                    },
                ],
                Some(record_value),
                span,
            ),
            return_ty: record_ty,
            span,
            device: false,
            role: AirOriginRole::Primal,
        }],
    };
    let context = AirToMirContext {
        types: Some(&types),
        ..AirToMirContext::new()
    };
    let mir = to_mir_program(&program, &context).expect("AIR record should lower");
    validate_program(&mir, &MirValidationContext::new(&types))
        .expect("lowered record aggregate should validate");
    assert!(
        mir.functions[0].blocks[0]
            .statements
            .iter()
            .any(|statement| {
                matches!(
                    &statement.kind,
                    MirStatementKind::Construct { aggregate, .. }
                        if aggregate.kind == MirAggregateKind::Record
                )
            })
    );
}
