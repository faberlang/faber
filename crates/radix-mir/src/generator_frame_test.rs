//! Tests for shared generator frame planning.

use crate::generator_frame::{GeneratorFrameField, GeneratorYieldState, analyze_generator};
use crate::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirParam,
    MirParamMode, MirRuntimeCall, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind,
    MirType,
};
use radix_hir::DefId;
use radix_lexer::Span;
use radix_types::TypeId;

fn function(blocks: Vec<MirBlock>, params: Vec<MirParam>, locals: Vec<MirLocal>) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: Some(DefId(0)),
        name: None,
        params,
        locals,
        temps: Vec::new(),
        blocks,
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: true,
        shader_stage: None,
        span: Span::default(),
    }
}

fn cede() -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Cede,
                args: Vec::new(),
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
        span: Span::default(),
    }
}

fn block(id: u32, statements: Vec<MirStatement>) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
        span: Span::default(),
    }
}

fn parameter(local: u32) -> MirParam {
    MirParam {
        local: MirLocalId(local),
        name: None,
        ty: MirType::semantic(TypeId(0)),
        mode: MirParamMode::Owned,
        span: Span::default(),
    }
}

fn local(id: u32) -> MirLocal {
    MirLocal {
        id: MirLocalId(id),
        name: None,
        ty: MirType::semantic(TypeId(0)),
        mutable: true,
        span: Span::default(),
    }
}

#[test]
fn no_yield_plan_retains_parameters_but_not_other_locals() {
    let function = function(
        vec![block(0, Vec::new())],
        vec![parameter(2)],
        vec![local(2), local(9)],
    );
    let plan = analyze_generator(&function);
    assert_eq!(
        plan.fields,
        vec![GeneratorFrameField {
            local: MirLocalId(2),
            parameter: true
        }]
    );
    assert_eq!(plan.yields.len(), 0);
    assert_eq!(plan.done_state, -1);
}

#[test]
fn yield_states_follow_block_and_statement_source_order() {
    let function = function(
        vec![block(7, vec![cede(), cede()]), block(3, vec![cede()])],
        vec![parameter(1)],
        vec![local(2), local(1), local(3)],
    );
    let plan = analyze_generator(&function);
    assert_eq!(
        plan.yields,
        vec![
            GeneratorYieldState {
                state: 1,
                block: MirBlockId(7),
                statement: 0
            },
            GeneratorYieldState {
                state: 2,
                block: MirBlockId(7),
                statement: 1
            },
            GeneratorYieldState {
                state: 3,
                block: MirBlockId(3),
                statement: 0
            },
        ]
    );
    assert_eq!(
        plan.fields,
        vec![
            GeneratorFrameField {
                local: MirLocalId(1),
                parameter: true
            },
            GeneratorFrameField {
                local: MirLocalId(2),
                parameter: false
            },
            GeneratorFrameField {
                local: MirLocalId(3),
                parameter: false
            },
        ]
    );
    assert_eq!(plan.done_state, -1);
}
