use crate::passes::reduction_lockstep_desugar::desugar;
use crate::{IndexExpr, NumericWidth, TypeTable};
use radix_hir::visit::HirVisitor;
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId,
    HirItem, HirItemKind, HirModule, HirReductionLockstep, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::{Primitive, Type};

const FIRST: DefId = DefId(1);
const SECOND: DefId = DefId(2);
const BINDER: DefId = DefId(4);
const EXTRA: DefId = DefId(5);

fn path(def: DefId, id: u32, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(def),
        ty: Some(ty),
        span: Span::default(),
    }
}
fn call(id: u32, ty: radix_types::TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Call(
            Box::new(HirExpression {
                id: HirId(id + 1),
                kind: HirExpressionKind::Path(DefId(100)),
                ty: None,
                span: Span::default(),
            }),
            Vec::new(),
            Vec::new(),
            None,
        ),
        ty: Some(ty),
        span: Span::default(),
    }
}
fn tensor_types(types: &mut TypeTable) -> (radix_types::TypeId, radix_types::TypeId) {
    let elem = types.primitive(Primitive::Int);
    let one = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![one]));
    let tensor = types.intern(Type::Tensor(elem, shape));
    (elem, tensor)
}
fn reduction(
    source: HirExpression,
    extra_source: HirExpression,
    elem: radix_types::TypeId,
) -> HirExpression {
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(20),
            kind: HirStatementKind::Expr(path(EXTRA, 21, elem)),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(source),
            lockstep: vec![HirReductionLockstep {
                source: extra_source,
                binding: (EXTRA, Symbol(7)),
                raw_binding: None,
            }],
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((BINDER, Symbol(6))),
            filter: Some(Box::new(path(EXTRA, 22, elem))),
            body: Some(body),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: Some(elem),
        span: Span::default(),
    }
}
fn module(expr: HirExpression) -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(30),
                kind: HirStatementKind::Expr(expr),
                span: Span::default(),
            }],
            None,
            Span::default(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}
fn reduction_tail(module: &HirModule) -> &HirExpression {
    let HirStatementKind::Expr(expr) = &module.entry.as_ref().unwrap().statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::Block(block) = &expr.kind else {
        panic!("lockstep is wrapped in a block")
    };
    block.expr.as_deref().unwrap()
}

#[test]
fn desugars_lockstep_to_a_single_reduction_with_coordinate_indexed_extra_binding() {
    let mut types = TypeTable::new();
    let (elem, tensor) = tensor_types(&mut types);
    let mut interner = Interner::new();
    let original = reduction(path(FIRST, 11, tensor), path(SECOND, 12, tensor), elem);
    let mut hir = module(original);
    desugar(&mut hir, &mut types, &mut interner);
    let tail = reduction_tail(&hir);
    assert_eq!(tail.id, HirId(10));
    assert_eq!(tail.ty, Some(elem));
    let HirExpressionKind::Reduction {
        lockstep,
        coordinates,
        walk_coordinates,
        filter,
        body: Some(body),
        ..
    } = &tail.kind
    else {
        panic!()
    };
    assert!(lockstep.is_empty());
    assert_eq!(coordinates.len(), 1);
    assert!(walk_coordinates.is_empty());
    let HirStatementKind::Local(local) = &body.statements[0].kind else {
        panic!()
    };
    assert_eq!(local.def_id, EXTRA);
    assert_eq!(local.ty, Some(elem));
    let HirExpressionKind::Index(_, init_index) = &local.init.as_ref().unwrap().kind else {
        panic!()
    };
    assert!(matches!(
        types.get(init_index.ty.unwrap()),
        Type::BoundedArray { element, capacity }
            if *element == elem && matches!(types.get_index(*capacity), IndexExpr::Literal(1))
    ));
    let HirExpressionKind::Index(_, filter_index) = &filter.as_ref().unwrap().kind else {
        panic!()
    };
    assert_eq!(filter_index.ty, init_index.ty);
}

#[test]
fn repeated_filter_binders_receive_distinct_indexed_subtrees() {
    let mut types = TypeTable::new();
    let (elem, tensor) = tensor_types(&mut types);
    let mut expr = reduction(path(FIRST, 11, tensor), path(SECOND, 12, tensor), elem);
    let HirExpressionKind::Reduction { filter, .. } = &mut expr.kind else {
        panic!()
    };
    *filter = Some(Box::new(HirExpression {
        id: HirId(25),
        kind: HirExpressionKind::Array(vec![
            HirArrayElement::Expr(path(EXTRA, 22, elem)),
            HirArrayElement::Expr(path(EXTRA, 24, elem)),
        ]),
        ty: None,
        span: Span::default(),
    }));
    let mut hir = module(expr);
    desugar(&mut hir, &mut types, &mut Interner::new());

    let HirExpressionKind::Reduction {
        filter: Some(filter),
        ..
    } = &reduction_tail(&hir).kind
    else {
        panic!()
    };
    let HirExpressionKind::Array(elements) = &filter.kind else {
        panic!()
    };
    assert_eq!(elements.len(), 2);
    assert!(elements.iter().all(|element| matches!(
        element,
        HirArrayElement::Expr(HirExpression {
            kind: HirExpressionKind::Index(..),
            ..
        })
    )));

    #[derive(Default)]
    struct ExprIds(Vec<HirId>);
    impl HirVisitor for ExprIds {
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.0.push(expr.id);
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut ids = ExprIds::default();
    ids.visit_expr(filter);
    let unique: std::collections::HashSet<_> = ids.0.iter().copied().collect();
    assert_eq!(unique.len(), ids.0.len());
}

#[test]
fn hoists_primary_then_extra_call_sources_in_authored_order() {
    let mut types = TypeTable::new();
    let (elem, tensor) = tensor_types(&mut types);
    let mut hir = module(reduction(call(40, tensor), call(42, tensor), elem));
    desugar(&mut hir, &mut types, &mut Interner::new());
    let HirStatementKind::Expr(wrapper) = &hir.entry.as_ref().unwrap().statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::Block(block) = &wrapper.kind else {
        panic!()
    };
    assert_eq!(block.statements.len(), 2);
    let call_ids: Vec<_> = block.statements[..2]
        .iter()
        .map(|stmt| {
            let HirStatementKind::Local(local) = &stmt.kind else {
                panic!()
            };
            local.init.as_ref().unwrap().id
        })
        .collect();
    assert_eq!(call_ids, vec![HirId(40), HirId(42)]);
}

#[test]
fn kernel_coordinates_use_i32() {
    let mut types = TypeTable::new();
    let (elem, tensor) = tensor_types(&mut types);
    let mut interner = Interner::new();
    let expr = reduction(path(FIRST, 11, tensor), path(SECOND, 12, tensor), elem);
    let function = HirFunction {
        name: Symbol(1),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(30),
                kind: HirStatementKind::Expr(expr),
                span: Span::default(),
            }],
            None,
            Span::default(),
        )),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: true,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    };
    let mut hir = HirModule {
        items: vec![HirItem {
            id: HirId(1),
            def_id: DefId(50),
            annotations: Vec::new(),
            kind: HirItemKind::Function(Box::new(function)),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    desugar(&mut hir, &mut types, &mut interner);
    let HirItemKind::Function(function) = &hir.items[0].kind else {
        panic!()
    };
    let HirStatementKind::Expr(wrapper) = &function.body.as_ref().unwrap().statements[0].kind
    else {
        panic!()
    };
    let HirExpressionKind::Block(block) = &wrapper.kind else {
        panic!()
    };
    let reduction = block.expr.as_deref().unwrap();
    let HirExpressionKind::Reduction {
        coordinates,
        body: Some(body),
        ..
    } = &reduction.kind
    else {
        panic!()
    };
    assert_eq!(coordinates.len(), 1);
    let HirStatementKind::Local(local) = &body.statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::Index(_, index) = &local.init.as_ref().unwrap().kind else {
        panic!()
    };
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    assert!(matches!(
        types.get(index.ty.unwrap()),
        Type::BoundedArray { element, capacity }
            if *element == i32_ty && matches!(types.get_index(*capacity), IndexExpr::Literal(1))
    ));
    let HirExpressionKind::Array(coords) = &index.kind else {
        panic!()
    };
    let HirArrayElement::Expr(coord) = &coords[0] else {
        panic!()
    };
    assert!(matches!(
        types.get(coord.ty.unwrap()),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32)
    ));
}

#[test]
fn range_and_tensor_lockstep_are_not_desugared_as_tensor_indexing() {
    let mut types = TypeTable::new();
    let (elem, tensor) = tensor_types(&mut types);
    let range_ty = types.intervallum(elem);
    let range = HirExpression {
        id: HirId(40),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(path(DefId(50), 41, elem)),
            end: Box::new(path(DefId(51), 42, elem)),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            implied_start: true,
            kind: radix_hir::HirRangeKind::Exclusive,
        },
        ty: Some(range_ty),
        span: Span::default(),
    };
    for (first, second) in [
        (range.clone(), path(SECOND, 12, tensor)),
        (path(FIRST, 11, tensor), range.clone()),
    ] {
        let mut hir = module(reduction(first, second, elem));
        desugar(&mut hir, &mut types, &mut Interner::new());
        let HirStatementKind::Expr(expr) = &hir.entry.as_ref().unwrap().statements[0].kind else {
            panic!("reduction")
        };
        let HirExpressionKind::Reduction {
            source, lockstep, ..
        } = &expr.kind
        else {
            panic!("mixed sources must remain a lockstep reduction")
        };
        assert_eq!(lockstep.len(), 1);
        assert!(
            matches!(
                source.kind,
                HirExpressionKind::Range {
                    implied_start: true,
                    ..
                }
            ) || matches!(
                lockstep[0].source.kind,
                HirExpressionKind::Range {
                    implied_start: true,
                    ..
                }
            )
        );
    }
}

#[test]
fn synthetic_walk_coordinates_keep_ids_but_get_distinct_names() {
    let mut types = TypeTable::new();
    let (elem, tensor) = tensor_types(&mut types);
    let mut interner = Interner::new();
    let binder_name = interner.intern("__reducta_coord_0");
    let mut original = reduction(path(FIRST, 11, tensor), path(SECOND, 12, tensor), elem);
    let HirExpressionKind::Reduction {
        walk_coordinates, ..
    } = &mut original.kind
    else {
        panic!()
    };
    *walk_coordinates = vec![(DefId(200), binder_name), (DefId(201), binder_name)];
    let mut hir = module(original);
    desugar(&mut hir, &mut types, &mut interner);
    let HirExpressionKind::Reduction { coordinates, .. } = &reduction_tail(&hir).kind else {
        panic!()
    };
    assert_eq!(
        coordinates.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
        [DefId(200), DefId(201)]
    );
    assert_ne!(coordinates[0].1, binder_name);
    assert_ne!(coordinates[0].1, coordinates[1].1);
}

#[test]
fn grouped_lockstep_remains_for_qualification() {
    let mut types = TypeTable::new();
    let (elem, tensor) = tensor_types(&mut types);
    for (grouped, thread) in [(true, false), (true, true)] {
        let mut original = reduction(path(FIRST, 11, tensor), path(SECOND, 12, tensor), elem);
        let HirExpressionKind::Reduction { group, filum, .. } = &mut original.kind else {
            panic!()
        };
        *group = grouped.then(|| Box::new(path(FIRST, 13, elem)));
        *filum = thread.then_some(radix_hir::HirFilumDirective::Lane);
        let mut hir = module(original);
        desugar(&mut hir, &mut types, &mut Interner::new());
        let HirStatementKind::Expr(expr) = &hir.entry.as_ref().unwrap().statements[0].kind else {
            panic!()
        };
        let HirExpressionKind::Reduction { lockstep, .. } = &expr.kind else {
            panic!("unsupported head must remain intact")
        };
        assert_eq!(lockstep.len(), 1);
    }
}

#[test]
fn desugared_kernel_lockstep_passes_kernel_legality() {
    let mut fixture = crate::test_support::analyze_source_la(
        r"
@ nucleum
functio lockstep_sum(tensor<f32, [6]> a, tensor<f32, [6]> b) → f32 {
    redde reducta via summa ex a cum b sit x cum y {
        redde x * y
    }
}

@ nucleum
functio lockstep_grid(tensor<f32, [2, 3]> a, tensor<f32, [2, 3]> b) → f32 {
    redde reducta via summa ex a cum b apud [i, j] sit x cum y {
        redde x * y
    }
}
",
    );
    assert!(
        fixture.is_ok(),
        "source should analyze cleanly: {:?}",
        fixture.diagnostics
    );
    let mut hir = fixture.result.hir.take().expect("hir");
    desugar(&mut hir, &mut fixture.result.types, &mut fixture.interner);
    let report = crate::passes::kernel_legality::check(
        &hir,
        &fixture.result.resolver,
        &fixture.result.types,
        &fixture.interner,
        &fixture.result.tensor_edge_policies,
    );
    assert!(
        report.errors.is_empty(),
        "desugared kernel lockstep must pass kernel legality without nucleum_host_type: {:?}",
        report.errors
    );
}

/// A converted lockstep binder converts the indexed member into its own prelude
/// local, once per element ahead of the filter, so the filter and term read the
/// converted binder and no body local or filter rewrite is introduced.
#[test]
fn keeps_a_converted_lockstep_binder_in_the_prelude_and_indexes_its_conversion() {
    let mut types = TypeTable::new();
    let (elem, tensor) = tensor_types(&mut types);
    let mut interner = Interner::new();
    let mut expr = reduction(path(FIRST, 1, tensor), path(SECOND, 2, tensor), elem);
    let raw = DefId(90);
    let HirExpressionKind::Reduction { prelude, .. } = &mut expr.kind else {
        panic!()
    };
    prelude.push(HirStatement {
        id: HirId(40),
        kind: HirStatementKind::Local(radix_hir::HirLocal {
            def_id: EXTRA,
            name: Symbol(7),
            ty: Some(elem),
            init: Some(HirExpression {
                id: HirId(41),
                kind: HirExpressionKind::Conversion {
                    source: Box::new(path(raw, 42, elem)),
                    target: radix_hir::HirConversionTarget::Type(elem),
                    params: Vec::new(),
                    recovery: None,
                    route: None,
                    implicit: None,
                },
                ty: Some(elem),
                span: Span::default(),
            }),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Span::default(),
    });
    let mut module = module(expr);
    desugar(&mut module, &mut types, &mut interner);
    let reduction = reduction_tail(&module);
    let HirExpressionKind::Reduction {
        lockstep,
        prelude,
        filter,
        body,
        ..
    } = &reduction.kind
    else {
        panic!("expected the desugared reduction")
    };
    assert!(
        lockstep.is_empty(),
        "the joined head becomes one indexed walk"
    );
    let local = prelude
        .iter()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) if local.def_id == EXTRA => Some(local),
            _ => None,
        })
        .expect("the converted binder keeps its prelude local");
    let init = local.init.as_ref().expect("conversion initializer");
    let HirExpressionKind::Conversion { source, .. } = &init.kind else {
        panic!(
            "expected the conversion to stay in place, got {:?}",
            init.kind
        );
    };
    assert!(
        !matches!(source.kind, HirExpressionKind::Path(_)),
        "the conversion operand becomes the indexed member, got {:?}",
        source.kind
    );
    assert!(
        !body
            .as_ref()
            .is_some_and(|body| body.statements.iter().any(|stmt| {
                matches!(&stmt.kind, HirStatementKind::Local(local) if local.def_id == EXTRA)
            })),
        "a converted member takes no post-filter body local"
    );
    assert!(
        matches!(filter.as_deref().map(|filter| &filter.kind), Some(HirExpressionKind::Path(def)) if *def == EXTRA),
        "the filter reads the converted prelude local"
    );
}
