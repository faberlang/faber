use super::*;
use radix_lexer::Span;
use radix_mir_core::{
    MirBlock, MirBlockId, MirCallee, MirConstant, MirFunctionId, MirOperand, MirStatement,
    MirTerminator, MirType,
};
use radix_types::{Primitive, TypeTable};

fn generator(
    return_ty: MirType,
    terminator: MirTerminatorKind,
    statements: Vec<MirStatement>,
    error_ty: Option<MirType>,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: terminator,
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty,
        error_ty,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

#[test]
fn materialization_rejects_unconditional_loops_failable_and_effectful_generators() {
    let types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let finite = generator(number, MirTerminatorKind::Return(None), Vec::new(), None);
    assert!(generator_can_be_materialized(&finite));

    let infinite = generator(
        number,
        MirTerminatorKind::Branch {
            condition: MirOperand::Constant(MirConstant::Bool(true)),
            then_block: MirBlockId(0),
            else_block: MirBlockId(0),
        },
        Vec::new(),
        None,
    );
    assert!(!generator_can_be_materialized(&infinite));

    let failable = generator(
        number,
        MirTerminatorKind::Return(None),
        Vec::new(),
        Some(number),
    );
    assert!(!generator_can_be_materialized(&failable));

    let effectful = generator(
        number,
        MirTerminatorKind::Return(None),
        vec![MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![MirOperand::Constant(MirConstant::String(
                    radix_lexer::Symbol(0),
                ))],
            },
            span: Span::default(),
        }],
        None,
    );
    assert!(!generator_can_be_materialized(&effectful));
}
