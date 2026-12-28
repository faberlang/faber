//! Unit tests for the empty-source fallback of a grid reduction.

use super::empty_reduction::{EmptyFallback, empty_reduction};
use radix::module::lexer::Span;
use radix_mir::{
    MirBlock, MirBlockId, MirFilumCoordinate, MirFilumForm, MirFilumGroupOp, MirFilumReduceOp,
    MirFunction, MirFunctionId, MirIntrinsic, MirLocal, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirPlaceBase, MirReduceOp, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTemp, MirTempId, MirTerminator, MirTerminatorKind, MirType,
};

/// The whole-body MIR of an empty-source ungrouped grid quantifier kernel
/// returning its scalar result:
/// `fn t(tensor<bool, [0]> a) → bool { return reduce via all|any from a ... }`.
fn boolean_quantifier_kernel(op: MirReduceOp, group: bool) -> MirFunction {
    let span = Span::default();
    let boolean = MirType::semantic(radix_types::TypeId(0));
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: boolean,
            mode: MirParamMode::Owned,
            span,
        }],
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: boolean,
            mutable: false,
            span,
        }],
        temps: vec![MirTemp {
            id: MirTempId(0),
            ty: boolean,
            span,
        }],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: Some(MirPlace {
                        base: MirPlaceBase::Temp(MirTempId(0)),
                        projections: Vec::new(),
                    }),
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                            virtual_domain: None,
                            ordered: false,
                            op,
                            form: MirFilumForm::Grid,
                            filum_binder: None,
                            term_binder: MirLocalId(1),
                            term_binder_name: None,
                            coordinates: vec![MirFilumCoordinate {
                                local: MirLocalId(1),
                                name: None,
                            }],
                            lane_width: 256,
                            term_body: Vec::new(),
                            term_captures: Some(0),
                            term_result: MirLocalId(1),
                            term_ty: boolean,
                            group: group.then(|| MirFilumGroupOp {
                                dimensions: Vec::new(),
                                result_element_ty: boolean,
                                keys: Vec::new(),
                            }),
                        }),
                        args: vec![MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: Vec::new(),
                        })],
                        return_ty: boolean,
                    },
                },
                span,
            }],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(0)))),
                span,
            },
            span,
        }],
        return_ty: boolean,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn an_empty_quantifier_source_answers_from_its_identity() {
    for (op, identity) in [(MirReduceOp::All, true), (MirReduceOp::Any, false)] {
        let kernel = boolean_quantifier_kernel(op, false);
        let fact = empty_reduction(&kernel, &[Some(MirLocalId(0))], false)
            .expect("the quantifier's empty source is recognized");
        assert_eq!(fact.output_resource, 0);
        assert_eq!(fact.element, 0);
        assert_eq!(fact.fallback, EmptyFallback::Bool(identity));
    }
}

#[test]
fn a_grouped_quantifier_and_a_declared_form_are_not_recognized() {
    // A grouped quantifier has no whole-kernel fallback store.
    let grouped = boolean_quantifier_kernel(MirReduceOp::All, true);
    assert_eq!(
        empty_reduction(&grouped, &[Some(MirLocalId(0))], false),
        None
    );
    // The declared (non-grid) form is not a whole-kernel fold either.
    let mut declared = boolean_quantifier_kernel(MirReduceOp::All, false);
    if let MirStatementKind::RuntimeCall { call, .. } = &mut declared.blocks[0].statements[0].kind {
        if let MirIntrinsic::ThreadReduce(filum) = &mut call.intrinsic {
            filum.form = MirFilumForm::Declared;
        }
    }
    assert_eq!(
        empty_reduction(&declared, &[Some(MirLocalId(0))], false),
        None
    );
}
