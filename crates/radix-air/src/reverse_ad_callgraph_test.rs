//! Consumer pin for the `DefId` call edge emitted by Tier-B closure lifting.

use super::reverse_ad_callgraph::{
    build_call_graph, generate_companions_bottom_up, generate_companions_bottom_up_selected,
};
use crate::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirOriginRole, AirParam, AirProgram,
    AirValueId,
};
use handroll::FxHashMap;
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::TypeId;

const LIFTED_COMBINE: DefId = DefId(0x4000_0000);
const LOSS: DefId = DefId(7);

fn function(source: DefId, body: AirBlock) -> AirFunction {
    AirFunction {
        id: AirFunctionId(source.0),
        source,
        name: Symbol(0),
        params: vec![AirParam {
            value: AirValueId(0),
            source,
            name: Some(Symbol(1)),
            ty: TypeId(0),
            mode: HirParamMode::Owned,
            span: Span::default(),
        }],
        body,
        return_ty: TypeId(0),
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

#[test]
fn lifted_combine_def_id_is_reachable_from_the_annotated_primal() {
    let combine = function(
        LIFTED_COMBINE,
        AirBlock::new(vec![], Some(AirValueId(0)), Span::default()),
    );
    let loss = function(
        LOSS,
        AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: LIFTED_COMBINE,
                    args: vec![AirValueId(0)],
                },
                ty: TypeId(0),
                span: Span::default(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            Span::default(),
        ),
    );
    let order = build_call_graph(
        &AirProgram {
            functions: vec![loss, combine],
        },
        &[LOSS],
    )
    .expect("lifted callback is an in-program DefId call");

    assert_eq!(order.first(), Some(&LIFTED_COMBINE));
    assert_eq!(order.last(), Some(&LOSS));
}

#[test]
fn bottom_up_generation_builds_companions_for_a_straight_line_primal() {
    let (types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(4);
    let primal = crate::test_support::make_simple_loss_primal(tensor_ty, scalar_ty);
    let primal_def = primal.source;
    let program = AirProgram {
        functions: vec![primal],
    };

    let generated = generate_companions_bottom_up(
        &program,
        &[primal_def],
        &FxHashMap::default(),
        &FxHashMap::default(),
        &mut crate::AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        &mut Interner::new(),
    )
    .expect("a Mul+Mean primal generates an annotated companion");

    assert_eq!(generated.annotated_companions.len(), 1);
    assert!(generated.unannotated_companions.is_empty());
    assert!(generated.callee_info.contains_key(&primal_def));

    // All five companion fields retained; inferred wrt is declaration order.
    assert_eq!(generated.companion_links.len(), 1);
    let link = &generated.companion_links[0];
    assert!(!link.explicit_wrt);
    assert!(!link.device);
    assert_eq!(link.primal, program.functions[0].id);
    assert_eq!(link.backward, generated.annotated_companions[0].id);
    assert_eq!(
        link.wrt,
        program.functions[0]
            .params
            .iter()
            .map(|param| param.value)
            .collect::<Vec<_>>(),
        "inferred wrt lists differentiable params in declaration order"
    );
    let mut combined = program.clone();
    combined
        .functions
        .push(generated.annotated_companions[0].clone());
    assert!(
        crate::resolve_companion_link(&combined, link).is_some(),
        "companion link must resolve by Air handles alone"
    );
}

#[test]
fn companion_links_retain_explicit_wrt_written_order() {
    let (types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(4);
    let mut primal = crate::test_support::make_simple_loss_primal(tensor_ty, scalar_ty);
    // Distinct param sources so wrt selection resolves by DefId, not position guess.
    primal.params[0].source = DefId(10);
    primal.params[1].source = DefId(11);
    let x = primal.params[0].value;
    let w = primal.params[1].value;
    let primal_def = primal.source;
    let primal_id = primal.id;
    let program = AirProgram {
        functions: vec![primal],
    };

    // Explicit wrt written as w then x (reverse of declaration order).
    let mut selected = FxHashMap::default();
    selected.insert(primal_def, vec![DefId(11), DefId(10)]);

    let generated = generate_companions_bottom_up_selected(
        &program,
        &[primal_def],
        &FxHashMap::default(),
        &FxHashMap::default(),
        &mut crate::AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        &mut Interner::new(),
        &selected,
    )
    .expect("explicit wrt companion generates");

    assert_eq!(generated.companion_links.len(), 1);
    let link = &generated.companion_links[0];
    assert!(link.explicit_wrt);
    assert_eq!(link.wrt, vec![w, x], "explicit wrt keeps written order");
    assert_eq!(link.primal, primal_id);
    assert_eq!(link.backward, generated.annotated_companions[0].id);

    let mut combined = program;
    combined
        .functions
        .push(generated.annotated_companions[0].clone());
    let (resolved_primal, resolved_backward) =
        crate::resolve_companion_link(&combined, link).expect("explicit link resolves");
    assert_eq!(resolved_primal.id, primal_id);
    assert_eq!(resolved_backward.id, link.backward);
}

#[test]
fn single_record_gradient_slot_is_generated_in_declaration_order() {
    let (mut types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(4);
    let mut interner = Interner::new();
    let field = interner.intern("weight");
    let record_ty = types.record([(field, tensor_ty)]);
    let expected_slots = types.tuple(vec![record_ty, tensor_ty]);
    let primal = AirFunction {
        id: AirFunctionId(LOSS.0),
        source: LOSS,
        name: Symbol(0),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: DefId(70),
                name: Some(Symbol(70)),
                ty: record_ty,
                mode: HirParamMode::Owned,
                span: Span::default(),
            },
            AirParam {
                value: AirValueId(1),
                source: DefId(71),
                name: Some(Symbol(71)),
                ty: tensor_ty,
                mode: HirParamMode::Owned,
                span: Span::default(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Field {
                        object: AirValueId(0),
                        field: crate::AirFieldKey::Name(field),
                    },
                    ty: tensor_ty,
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: crate::AirTensorOp::Mul,
                        args: vec![AirValueId(2), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: crate::AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
                    },
                    ty: scalar_ty,
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(4)),
            Span::default(),
        ),
        return_ty: scalar_ty,
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let generated = generate_companions_bottom_up(
        &AirProgram {
            functions: vec![primal],
        },
        &[LOSS],
        &FxHashMap::default(),
        &FxHashMap::default(),
        &mut crate::AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        &mut interner,
    )
    .expect("a single record parameter is selected alongside every tensor parameter");

    assert_eq!(generated.annotated_companions.len(), 1);
    assert_eq!(
        generated.annotated_companions[0].return_ty, expected_slots,
        "the record slot keeps its declaration position before the tensor slot"
    );
}

#[test]
fn multiple_record_gradient_slots_are_refused_by_name() {
    let (mut types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(4);
    let mut interner = Interner::new();
    let first_field = interner.intern("first");
    let second_field = interner.intern("second");
    let first_record_ty = types.record([(first_field, tensor_ty)]);
    let second_record_ty = types.record([(second_field, tensor_ty)]);
    let primal = AirFunction {
        id: AirFunctionId(LOSS.0),
        source: LOSS,
        name: Symbol(0),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: DefId(70),
                name: Some(Symbol(70)),
                ty: first_record_ty,
                mode: HirParamMode::Owned,
                span: Span::default(),
            },
            AirParam {
                value: AirValueId(1),
                source: DefId(71),
                name: Some(Symbol(71)),
                ty: tensor_ty,
                mode: HirParamMode::Owned,
                span: Span::default(),
            },
            AirParam {
                value: AirValueId(2),
                source: DefId(72),
                name: Some(Symbol(72)),
                ty: second_record_ty,
                mode: HirParamMode::Owned,
                span: Span::default(),
            },
        ],
        body: AirBlock::new(vec![], Some(AirValueId(0)), Span::default()),
        return_ty: scalar_ty,
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let Err(errors) = generate_companions_bottom_up(
        &AirProgram {
            functions: vec![primal],
        },
        &[LOSS],
        &FxHashMap::default(),
        &FxHashMap::default(),
        &mut crate::AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        &mut interner,
    ) else {
        panic!("every record gradient slot must be refused before transform")
    };

    assert_eq!(errors.len(), 1);
    assert_eq!(
        errors[0].issue,
        "air_call_graph_record_gradient_slot_not_yet"
    );
}

#[test]
fn unrelated_cross_package_call_does_not_reject_reachable_graph() {
    let primal = function(
        LOSS,
        AirBlock::new(vec![], Some(AirValueId(0)), Span::default()),
    );
    let unrelated = function(
        DefId(8),
        AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: DefId(9001),
                    args: vec![AirValueId(0)],
                },
                ty: TypeId(0),
                span: Span::default(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            Span::default(),
        ),
    );

    let order = build_call_graph(
        &AirProgram {
            functions: vec![primal, unrelated],
        },
        &[LOSS],
    )
    .expect("unreachable functions do not participate in the call graph");
    assert_eq!(order, vec![LOSS]);
}

#[test]
fn cross_package_call_edge_is_refused_by_name() {
    let caller = function(
        LOSS,
        AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: DefId(9001),
                    args: vec![AirValueId(0)],
                },
                ty: TypeId(0),
                span: Span::default(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            Span::default(),
        ),
    );
    let Err(errors) = build_call_graph(
        &AirProgram {
            functions: vec![caller],
        },
        &[LOSS],
    ) else {
        panic!("cross-package call edge must be refused")
    };

    assert!(
        errors
            .iter()
            .any(|e| e.issue == "air_call_graph_cross_package_edge"),
        "refusal must name the cross-package boundary: {errors:?}"
    );
    assert!(
        errors
            .iter()
            .any(|e| e.functions.iter().any(|(id, _)| *id == DefId(9001))),
        "refusal must carry the foreign callee DefId(9001): {errors:?}"
    );
}

#[test]
fn bottom_up_generation_refuses_tied_record_argument_end_to_end() {
    let (mut types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(4);
    let mut interner = Interner::new();
    let a = interner.intern("a");
    let b = interner.intern("b");
    let record_ty = types.record([(a, tensor_ty), (b, tensor_ty)]);
    types.tuple(vec![record_ty]);
    types.tuple(vec![tensor_ty]);
    types.unit();

    let callee_def = DefId(10);
    let callee = AirFunction {
        id: AirFunctionId(0),
        source: callee_def,
        name: interner.intern("callee"),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(11),
            name: Some(interner.intern("p")),
            ty: record_ty,
            mode: HirParamMode::Owned,
            span: Span::default(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Field {
                        object: AirValueId(0),
                        field: crate::AirFieldKey::Name(a),
                    },
                    ty: tensor_ty,
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Field {
                        object: AirValueId(0),
                        field: crate::AirFieldKey::Name(b),
                    },
                    ty: tensor_ty,
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: crate::AirTensorOp::Add,
                        args: vec![AirValueId(1), AirValueId(2)],
                    },
                    ty: tensor_ty,
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(3)),
            Span::default(),
        ),
        return_ty: tensor_ty,
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let caller = AirFunction {
        id: AirFunctionId(1),
        source: LOSS,
        name: interner.intern("loss"),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(12),
            name: Some(interner.intern("x")),
            ty: tensor_ty,
            mode: HirParamMode::Owned,
            span: Span::default(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Record {
                        fields: vec![
                            crate::AirStructField {
                                name: a,
                                value: AirValueId(0),
                            },
                            crate::AirStructField {
                                name: b,
                                value: AirValueId(0),
                            },
                        ],
                    },
                    ty: record_ty,
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Call {
                        callee: callee_def,
                        args: vec![AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: crate::AirTensorOp::Mean,
                        args: vec![AirValueId(2)],
                    },
                    ty: scalar_ty,
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(3)),
            Span::default(),
        ),
        return_ty: scalar_ty,
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let program = AirProgram {
        functions: vec![caller, callee],
    };
    let Err(errors) = generate_companions_bottom_up(
        &program,
        &[LOSS],
        &FxHashMap::default(),
        &FxHashMap::default(),
        &mut crate::AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        &mut interner,
    ) else {
        panic!("tied record argument at call site must be refused end-to-end")
    };

    assert!(
        errors
            .iter()
            .any(|e| e.issue == "reverse_ad_record_tied_weight_unsettled"),
        "expected reverse_ad_record_tied_weight_unsettled, got {errors:?}"
    );
}

#[test]
fn bottom_up_generation_avoids_colliding_preexisting_companion_name() {
    let (types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(4);
    let mut interner = Interner::new();
    let callee_sym = interner.intern("callee");
    let colliding_sym = interner.intern("__backward_callee_1");
    let primal_sym = interner.intern("loss");

    let callee_def = DefId(10);
    let primal_def = DefId(20);
    let colliding_def = DefId(99);

    let callee = AirFunction {
        id: AirFunctionId(callee_def.0),
        source: callee_def,
        name: callee_sym,
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: callee_def,
                name: Some(interner.intern("x")),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: Span::default(),
            },
            AirParam {
                value: AirValueId(1),
                source: callee_def,
                name: Some(interner.intern("w")),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: Span::default(),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: crate::AirTensorOp::Mul,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: tensor_ty,
                span: Span::default(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            Span::default(),
        ),
        return_ty: tensor_ty,
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };

    // Simulate an imported companion function already occupying `"__backward_callee_1"`.
    let colliding_fn = AirFunction {
        id: AirFunctionId(colliding_def.0),
        source: colliding_def,
        name: colliding_sym,
        params: vec![],
        body: AirBlock::new(vec![], None, Span::default()),
        return_ty: scalar_ty,
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let primal = AirFunction {
        id: AirFunctionId(primal_def.0),
        source: primal_def,
        name: primal_sym,
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: primal_def,
                name: Some(interner.intern("x")),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: Span::default(),
            },
            AirParam {
                value: AirValueId(1),
                source: primal_def,
                name: Some(interner.intern("w")),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: Span::default(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Call {
                        callee: callee_def,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: crate::AirTensorOp::Mean,
                        args: vec![AirValueId(2)],
                    },
                    ty: scalar_ty,
                    span: Span::default(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(3)),
            Span::default(),
        ),
        return_ty: scalar_ty,
        span: Span::default(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let program = AirProgram {
        functions: vec![callee, colliding_fn, primal],
    };
    let generated = generate_companions_bottom_up(
        &program,
        &[primal_def],
        &FxHashMap::default(),
        &FxHashMap::default(),
        &mut crate::AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        &mut interner,
    )
    .expect("bottom-up generation succeeds around preexisting companion name");

    assert_eq!(generated.unannotated_companions.len(), 1);
    assert_eq!(generated.annotated_companions.len(), 1);
    let generated_name = interner.resolve(generated.unannotated_companions[0].name);
    assert_ne!(
        generated_name, "__backward_callee_1",
        "must skip preexisting companion name to avoid collision"
    );
    assert_eq!(generated_name, "__backward_callee_2");

    let caller = &generated.annotated_companions[0];
    let callee = generated.unannotated_companions[0].source;
    let args = caller
        .body
        .bindings
        .iter()
        .find_map(|binding| match &binding.expr {
            AirExpr::Call {
                callee: called,
                args,
            } if *called == callee => Some(args),
            _ => None,
        })
        .expect("caller invokes generated callee companion");
    assert_eq!(args.len(), 4, "two primals, residual, cotangent");
    let residual = caller
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == args[2])
        .expect("residual has a binding");
    assert!(matches!(
        residual.expr,
        AirExpr::Literal(crate::AirLiteral::Nil)
    ));
    assert_eq!(residual.ty, types.primitive(radix_types::Primitive::None));
}

#[test]
fn bottom_up_explicit_nested_record_selection_generates_frozen_slot() {
    use super::reverse_ad_callgraph::generate_companions_bottom_up_with_record_selections;
    use radix_types::companion_abi::{GradientSlot, gradient_plan, gradient_slot_with_selection};
    use radix_types::record_projection::RecordLeafSchema;

    let (mut types, tensor, scalar) = crate::test_support::setup_mul_mean_types(4);
    let mut interner = Interner::new();
    let inner = interner.intern("inner");
    let train = interner.intern("train");
    let frozen = interner.intern("frozen");
    let nested_ty = types.record([(train, tensor), (frozen, tensor)]);
    let record_ty = types.record([(inner, nested_ty)]);
    let paths = vec![vec![inner, train]];
    let GradientSlot::Record { gradient, plan } =
        gradient_slot_with_selection(record_ty, &paths, &mut types, &interner)
            .unwrap()
            .unwrap()
    else {
        panic!("record slot")
    };
    assert_eq!(plan.selected, paths);
    assert_eq!(plan.frozen, vec![vec![inner, frozen]]);
    types.tuple(vec![gradient]);
    let source = DefId(70);
    let primal_def = DefId(71);
    let span = Span::default();
    let binding = |value, expr, ty| AirBinding {
        value: AirValueId(value),
        expr,
        ty,
        span,
        role: AirOriginRole::Primal,
    };
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: primal_def,
        name: interner.intern("loss"),
        params: vec![AirParam {
            value: AirValueId(0),
            source,
            name: None,
            ty: record_ty,
            mode: HirParamMode::Owned,
            span,
        }],
        body: AirBlock::new(
            vec![
                binding(
                    1,
                    AirExpr::Field {
                        object: AirValueId(0),
                        field: crate::AirFieldKey::Name(inner),
                    },
                    nested_ty,
                ),
                binding(
                    2,
                    AirExpr::Field {
                        object: AirValueId(1),
                        field: crate::AirFieldKey::Name(train),
                    },
                    tensor,
                ),
                binding(
                    3,
                    AirExpr::Field {
                        object: AirValueId(1),
                        field: crate::AirFieldKey::Name(frozen),
                    },
                    tensor,
                ),
                binding(
                    4,
                    AirExpr::TensorOp {
                        op: crate::AirTensorOp::Mul,
                        args: vec![AirValueId(2), AirValueId(3)],
                    },
                    tensor,
                ),
                binding(
                    5,
                    AirExpr::TensorOp {
                        op: crate::AirTensorOp::Mean,
                        args: vec![AirValueId(4)],
                    },
                    scalar,
                ),
            ],
            Some(AirValueId(5)),
            span,
        ),
        return_ty: scalar,
        span,
        device: false,
        role: AirOriginRole::Primal,
    };
    let program = AirProgram {
        functions: vec![primal],
    };
    let generate = |interner: &mut Interner,
                    selections: &FxHashMap<DefId, Vec<Vec<Symbol>>>,
                    selected_params: &FxHashMap<DefId, Vec<DefId>>| {
        generate_companions_bottom_up_with_record_selections(
            &program,
            &[primal_def],
            &FxHashMap::default(),
            &FxHashMap::default(),
            &mut crate::AirNameAllocator::new(),
            &types,
            &FxHashMap::default(),
            interner,
            selected_params,
            &FxHashMap::default(),
            selections,
        )
    };
    let generated = generate(
        &mut interner,
        &FxHashMap::from_iter([(primal_def, paths.clone())]),
        &FxHashMap::default(),
    )
    .unwrap();
    let companion = &generated.annotated_companions[0];
    assert_eq!(companion.return_ty, types.find_tuple(&[gradient]).unwrap());
    assert_eq!(generated.callee_info[&primal_def].param_count, 1);
    assert_eq!(generated.companion_links[0].wrt, vec![AirValueId(0)]);
    let result = companion.body.bindings.last().unwrap();
    let AirExpr::Tuple(slots) = &result.expr else {
        panic!("tuple result")
    };
    let outer = companion
        .body
        .bindings
        .iter()
        .find(|b| b.value == slots[0])
        .unwrap();
    let AirExpr::Record { fields } = &outer.expr else {
        panic!("outer gradient")
    };
    let inner_value = fields.iter().find(|f| f.name == inner).unwrap().value;
    let nested = companion
        .body
        .bindings
        .iter()
        .find(|b| b.value == inner_value)
        .unwrap();
    let AirExpr::Record { fields } = &nested.expr else {
        panic!("nested gradient")
    };
    let frozen_value = fields.iter().find(|f| f.name == frozen).unwrap().value;
    let frozen_slot = companion
        .body
        .bindings
        .iter()
        .find(|b| b.value == frozen_value)
        .unwrap();
    assert!(matches!(
        frozen_slot.expr,
        AirExpr::Literal(crate::AirLiteral::Nil)
    ));
    assert_eq!(
        frozen_slot.ty,
        types.primitive(radix_types::Primitive::None)
    );
    let projection = &generated.callee_info[&primal_def]
        .record_projection
        .as_ref()
        .unwrap()
        .1;
    assert_eq!(gradient_plan(projection, &types).unwrap(), plan);
    let schema = RecordLeafSchema::extract(source, record_ty, &types, &interner).unwrap();
    assert_eq!(schema.select(&paths, &types).unwrap(), *projection);
    let wrong = interner.intern("missing");
    assert!(
        generate(
            &mut interner,
            &FxHashMap::from_iter([(primal_def, vec![vec![wrong]])]),
            &FxHashMap::default()
        )
        .is_err()
    );
    assert!(
        generate(
            &mut interner,
            &FxHashMap::from_iter([(DefId(999), paths.clone())]),
            &FxHashMap::default()
        )
        .is_err()
    );
    assert!(
        generate(
            &mut interner,
            &FxHashMap::from_iter([(primal_def, paths.clone())]),
            &FxHashMap::from_iter([(primal_def, vec![source])])
        )
        .is_err()
    );
    let caller_def = DefId(72);
    let mut caller = program.functions[0].clone();
    caller.id = AirFunctionId(2);
    caller.source = caller_def;
    caller.body = AirBlock::new(
        vec![binding(
            6,
            AirExpr::Call {
                callee: primal_def,
                args: vec![AirValueId(0)],
            },
            scalar,
        )],
        Some(AirValueId(6)),
        span,
    );
    let linked_program = AirProgram {
        functions: vec![program.functions[0].clone(), caller],
    };
    let err = generate_companions_bottom_up_with_record_selections(
        &linked_program,
        &[caller_def, primal_def],
        &FxHashMap::default(),
        &FxHashMap::default(),
        &mut crate::AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        &mut interner,
        &FxHashMap::default(),
        &FxHashMap::default(),
        &FxHashMap::from_iter([(primal_def, paths)]),
    )
    .err()
    .expect("a selected callee must not drop the caller's frozen cotangents");
    assert_eq!(err[0].issue, "air_call_graph_record_selection_called");
}
