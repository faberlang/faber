use super::*;
use crate::{
    HirAnnotation, HirAnnotationField, HirAnnotationValue, HirBlockEnd, HirExpression,
    HirExpressionKind, HirId, HirLiteral, HirSourceAnchorId,
};
use radix_lexer::{Span, Symbol};

fn annotation_expr() -> HirAnnotation {
    HirAnnotation {
        family: Symbol(0),
        fields: vec![HirAnnotationField {
            name: Symbol(1),
            value: HirAnnotationValue::Expr(Box::new(HirExpression {
                id: HirId(0),
                kind: HirExpressionKind::Literal(HirLiteral::Int(42)),
                ty: None,
                span: Span::default(),
            })),
            span: Span::default(),
        }],
        brace_authored: true,
        raw_args: Vec::new(),
        has_unpromoted_args: false,
        contract_id: None,
        span: Span::default(),
    }
}

// PRP-016: read-only visitor must walk into annotation Expr payloads.
struct ExprCollector {
    seen: Vec<u64>,
}
impl HirVisitor for ExprCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        if let HirExpressionKind::Literal(HirLiteral::Int(n)) = &expr.kind {
            self.seen.push(*n);
        }
        walk_expr(self, expr);
    }
}

#[test]
fn carried_reduction_walk_visits_init_carry_and_walk() {
    use crate::nodes::DefId;

    struct Collector {
        literals: Vec<u64>,
        defs: Vec<DefId>,
    }
    impl HirVisitor for Collector {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Literal(HirLiteral::Int(value)) = &expr.kind {
                self.literals.push(*value);
            }
            walk_expr(self, expr);
        }
        fn visit_def(&mut self, def_id: crate::nodes::DefId, _name: Symbol) {
            self.defs.push(def_id);
        }
    }

    let expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::CarriedReduction {
            init: Box::new(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Literal(HirLiteral::Int(10)),
                ty: None,
                span: Span::default(),
            }),
            carry: (DefId(3), Symbol(3)),
            walk: Box::new(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Literal(HirLiteral::Int(20)),
                ty: None,
                span: Span::default(),
            }),
        },
        ty: None,
        span: Span::default(),
    };
    let mut collector = Collector {
        literals: Vec::new(),
        defs: Vec::new(),
    };
    collector.visit_expr(&expr);
    assert_eq!(collector.literals, vec![10, 20]);
    assert_eq!(collector.defs, vec![DefId(3)]);
}

#[test]
fn visitor_sees_annotation_expressions() {
    let ann = annotation_expr();
    let mut collector = ExprCollector { seen: Vec::new() };
    collector.visit_annotation(&ann);
    assert_eq!(
        collector.seen,
        vec![42],
        "visitor must see Expr in annotation"
    );
}

// PRP-016 F3: mutable visitor must also walk annotation Expr payloads.
struct ExprMarker;
impl HirVisitorMut for ExprMarker {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        if let HirExpressionKind::Literal(HirLiteral::Int(n)) = &mut expr.kind {
            *n = 99;
        }
        walk_expr_mut(self, expr);
    }
}

#[test]
fn mut_visitor_sees_annotation_expressions() {
    let mut ann = annotation_expr();
    let mut marker = ExprMarker;
    marker.visit_annotation_mut(&mut ann);
    match &ann.fields[0].value {
        HirAnnotationValue::Expr(expr) => match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(n)) => {
                assert_eq!(*n, 99, "mutable visitor must modify Expr in annotation");
            }
            _ => panic!("expected literal"),
        },
        _ => panic!("expected expr"),
    }
}

// PRP-016 integration: walk_item must drive envelope annotations through
// visit_program, not just the standalone helper.
fn program_with_annotated_function() -> HirModule {
    use crate::nodes::{HirItem, HirItemKind};
    let func = HirFunction {
        name: Symbol(0),
        type_params: Vec::new(),
        params: Vec::new(),
        cli_args: None,
        ret_ty: None,
        err_ty: None,
        body: None,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };
    HirModule {
        items: vec![HirItem {
            annotations: vec![annotation_expr()],
            id: HirId(0),
            def_id: DefId(0),
            kind: HirItemKind::Function(Box::new(func)),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn visit_program_drives_function_annotations() {
    let program = program_with_annotated_function();
    let mut collector = ExprCollector { seen: Vec::new() };
    collector.visit_program(&program);
    assert_eq!(
        collector.seen,
        vec![42],
        "visit_program must reach function annotation Expr"
    );
}

#[test]
fn visit_program_mut_drives_function_annotations() {
    let mut program = program_with_annotated_function();
    let mut marker = ExprMarker;
    marker.visit_program_mut(&mut program);
    assert!(matches!(program.items[0].kind, HirItemKind::Function(_)));
    match &program.items[0].annotations[0].fields[0].value {
        HirAnnotationValue::Expr(expr) => match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(n)) => {
                assert_eq!(
                    *n, 99,
                    "visit_program_mut must reach function annotation Expr"
                );
            }
            _ => panic!("expected literal"),
        },
        _ => panic!("expected expr"),
    }
}

// PRP-075: walk_program/walk_program_mut must visit entry_annotations.
fn program_with_entry_annotations() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: vec![annotation_expr()],
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn visit_program_drives_entry_annotations() {
    let program = program_with_entry_annotations();
    let mut collector = ExprCollector { seen: Vec::new() };
    collector.visit_program(&program);
    assert_eq!(
        collector.seen,
        vec![42],
        "visit_program must reach entry_annotation Expr",
    );
}

#[test]
fn visit_program_mut_drives_entry_annotations() {
    let mut program = program_with_entry_annotations();
    let mut marker = ExprMarker;
    marker.visit_program_mut(&mut program);
    match &program.entry_annotations[0].fields[0].value {
        HirAnnotationValue::Expr(expr) => match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(n)) => {
                assert_eq!(*n, 99, "visit_program_mut must reach entry_annotation Expr");
            }
            _ => panic!("expected literal"),
        },
        _ => panic!("expected expr"),
    }
}

// U-2 validation step 2: `HirBlock.end` is a structural field, not a statement.
// A visitor counting statements must neither count nor recurse into it.
#[derive(Default)]
struct StatementCounter {
    statements: usize,
    blocks: usize,
}
impl HirVisitor for StatementCounter {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        self.statements += 1;
        walk_stmt(self, stmt);
    }
    fn visit_block(&mut self, block: &HirBlock) {
        self.blocks += 1;
        walk_block(self, block);
    }
}

#[test]
fn visitor_does_not_count_block_ends_as_statements() {
    let entry = HirBlock {
        discipline: Default::default(),
        statements: vec![HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Pass,
            span: Span::default(),
        }],
        expr: None,
        span: Span::default(),
        breakable: None,
        end: Some(HirBlockEnd {
            id: HirSourceAnchorId(7),
            span: Span::default(),
        }),
    };
    let program = HirModule {
        items: Vec::new(),
        entry: Some(entry),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let mut counter = StatementCounter::default();
    counter.visit_program(&program);
    assert_eq!(
        counter.statements, 1,
        "the block end must not be visited as a statement"
    );
    assert_eq!(counter.blocks, 1, "the entry block is visited once");
}

// Traversal symmetry contract: `Praefixum` wraps a real inner expression
// subtree, so both walkers must recurse into it. The artifact
// collector/validator mirrors this shape (artifact collector↔validator↔
// visitor symmetry).
fn prefix_expression(inner_id: HirId) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Comptime(Box::new(HirExpression {
            id: inner_id,
            kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
            ty: None,
            span: Span::default(),
        })),
        ty: None,
        span: Span::default(),
    }
}

#[test]
fn visitor_recurses_into_prefix_operand() {
    let expr = prefix_expression(HirId(5));
    let mut collector = ExprCollector { seen: Vec::new() };
    collector.visit_expr(&expr);
    assert_eq!(
        collector.seen,
        vec![7],
        "visit_expr must recurse into the Praefixum operand"
    );
}

#[test]
fn mut_visitor_recurses_into_prefix_operand() {
    let mut expr = prefix_expression(HirId(5));
    let mut marker = ExprMarker;
    marker.visit_expr_mut(&mut expr);
    let HirExpressionKind::Comptime(inner) = &expr.kind else {
        panic!("expected praefixum");
    };
    let HirExpressionKind::Literal(HirLiteral::Int(n)) = &inner.kind else {
        panic!("expected literal");
    };
    assert_eq!(*n, 99, "visit_expr_mut must reach the Praefixum operand");
}

// Type-alias generic parameters introduce DefIds, same as struct/enum/interface.
fn program_with_generic_type_alias() -> HirModule {
    use crate::nodes::{HirItem, HirItemKind, HirTypeAlias, HirTypeParam, HirTypeParamConstraint};
    use radix_syntax::GenericParamKind;
    use radix_types::TypeId;
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(0),
            def_id: DefId(1),
            kind: HirItemKind::TypeAlias(HirTypeAlias {
                name: Symbol(0),
                type_params: vec![HirTypeParam {
                    domain: None,
                    def_id: DefId(2),
                    kind: GenericParamKind::Type,
                    name: Symbol(3),
                    span: Span::default(),
                    constraint: HirTypeParamConstraint::Any,
                    default: None,
                }],
                ty: TypeId(0),
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[derive(Default)]
struct DefCollector {
    defs: Vec<u32>,
}
impl HirVisitor for DefCollector {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.defs.push(def_id.0);
    }
}
impl HirVisitorMut for DefCollector {
    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.defs.push(def_id.0);
    }
}

#[test]
fn visit_program_reports_type_alias_type_params() {
    let program = program_with_generic_type_alias();
    let mut collector = DefCollector::default();
    collector.visit_program(&program);
    assert_eq!(
        collector.defs,
        vec![1, 2],
        "visit_program must report the alias, then its type parameter"
    );
}

#[test]
fn visit_program_mut_reports_type_alias_type_params() {
    let mut program = program_with_generic_type_alias();
    let mut collector = DefCollector::default();
    collector.visit_program_mut(&mut program);
    assert_eq!(
        collector.defs,
        vec![1, 2],
        "visit_program_mut must report the alias, then its type parameter"
    );
}

// Interface method signatures carry their own contract-method DefId; a
// visitor that builds a definition index (the AIR specializer's id scan)
// must see it, same as struct methods reached through `walk_method`.
fn program_with_interface_methods() -> HirModule {
    use crate::nodes::{HirInterface, HirInterfaceMethod, HirItem, HirItemKind};
    let method = |def_id: u32| HirInterfaceMethod {
        def_id: DefId(def_id),
        availability: Vec::new(),
        name: Symbol(def_id),
        params: Vec::new(),
        ret_ty: None,
        err_ty: None,
        posture: radix_syntax::CallablePosture::SyncFinite,
        span: Span::default(),
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(0),
            def_id: DefId(1),
            kind: HirItemKind::Interface(HirInterface {
                sizes: Vec::new(),
                name: Symbol(0),
                type_params: Vec::new(),
                methods: vec![method(2), method(3)],
            }),
            span: Span::default(),
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn visit_program_reports_interface_method_defs() {
    let program = program_with_interface_methods();
    let mut collector = DefCollector::default();
    collector.visit_program(&program);
    assert_eq!(
        collector.defs,
        vec![1, 2, 3],
        "visit_program must report the interface, then each method's contract DefId"
    );
}

#[test]
fn visit_program_mut_reports_interface_method_defs() {
    let mut program = program_with_interface_methods();
    let mut collector = DefCollector::default();
    collector.visit_program_mut(&mut program);
    assert_eq!(
        collector.defs,
        vec![1, 2, 3],
        "visit_program_mut must report the interface, then each method's contract DefId"
    );
}

// Behaviour-level traversal tests for the less frequently exercised control,
// binding, and aggregate arms. Events retain their interleaving so order
// differences between expression children and definitions are observable.
#[derive(Debug, PartialEq, Eq)]
enum WalkEvent {
    Expr(u32),
    Def(u32),
}

#[derive(Default)]
struct EventCollector(Vec<WalkEvent>);
impl HirVisitor for EventCollector {
    fn visit_expr(&mut self, expr: &HirExpression) {
        self.0.push(WalkEvent::Expr(expr.id.0));
        walk_expr(self, expr);
    }

    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.0.push(WalkEvent::Def(def_id.0));
    }
}

impl HirVisitorMut for EventCollector {
    fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
        self.0.push(WalkEvent::Expr(expr.id.0));
        walk_expr_mut(self, expr);
    }

    fn visit_def(&mut self, def_id: DefId, _name: Symbol) {
        self.0.push(WalkEvent::Def(def_id.0));
    }
}

fn expr(id: u32, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span: Span::default(),
    }
}

fn tail(id: u32) -> HirBlock {
    HirBlock::simple(
        Vec::new(),
        Some(Box::new(expr(id, HirExpressionKind::Empty))),
        Span::default(),
    )
}

#[test]
fn reduction_lockstep_terms_and_definitions_keep_authored_order() {
    let mut tree = expr(
        0,
        HirExpressionKind::Reduction {
            op: crate::nodes::HirReductionOp::Sum,
            source: Box::new(expr(1, HirExpressionKind::Empty)),
            lockstep: vec![
                crate::nodes::HirReductionLockstep {
                    source: expr(2, HirExpressionKind::Empty),
                    binding: (DefId(14), Symbol(14)),
                    raw_binding: None,
                },
                crate::nodes::HirReductionLockstep {
                    source: expr(3, HirExpressionKind::Empty),
                    binding: (DefId(15), Symbol(15)),
                    raw_binding: None,
                },
            ],
            coordinates: vec![(DefId(10), Symbol(10))],
            walk_coordinates: vec![(DefId(11), Symbol(11))],
            group: None,
            filum: Some(crate::HirFilumDirective::Lane),
            binding: Some((DefId(13), Symbol(13))),
            filter: None,
            body: Some(tail(4)),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
    );
    let expected = vec![
        WalkEvent::Expr(0),
        WalkEvent::Def(10),
        WalkEvent::Def(11),
        WalkEvent::Def(13),
        WalkEvent::Def(14),
        WalkEvent::Def(15),
        WalkEvent::Expr(1),
        WalkEvent::Expr(2),
        WalkEvent::Expr(3),
        WalkEvent::Expr(4),
    ];

    let mut immutable = EventCollector::default();
    immutable.visit_expr(&tree);
    assert_eq!(immutable.0, expected);

    let mut mutable = EventCollector::default();
    mutable.visit_expr_mut(&mut tree);
    assert_eq!(mutable.0, expected);
}

#[test]
fn reduction_prelude_walks_raw_binder_and_ordered_locals_in_order() {
    use crate::nodes::{HirLocal, HirReductionOp, HirStatement, HirStatementKind};

    let prelude_stmt = |id: u32, def: u32, init: u32| HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(def),
            name: Symbol(def),
            ty: None,
            init: Some(expr(init, HirExpressionKind::Empty)),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: crate::nodes::HirLocalSize::None,
        }),
        span: Span::default(),
    };
    let mut tree = expr(
        0,
        HirExpressionKind::Reduction {
            op: HirReductionOp::Sum,
            source: Box::new(expr(1, HirExpressionKind::Empty)),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: Some((DefId(13), Symbol(13))),
            filter: None,
            body: Some(tail(4)),
            identity: None,
            mutable: false,
            prelude: vec![prelude_stmt(20, 21, 22), prelude_stmt(23, 13, 24)],
            raw_binding: Some((DefId(30), Symbol(30))),
        },
    );
    // Binding events precede their sources; the raw binder precedes the
    // ordered prelude locals, and each local reports its definition before
    // its initializer.
    let expected = vec![
        WalkEvent::Expr(0),
        WalkEvent::Def(13),
        WalkEvent::Def(30),
        WalkEvent::Def(21),
        WalkEvent::Expr(22),
        WalkEvent::Def(13),
        WalkEvent::Expr(24),
        WalkEvent::Expr(1),
        WalkEvent::Expr(4),
    ];

    let mut immutable = EventCollector::default();
    immutable.visit_expr(&tree);
    assert_eq!(immutable.0, expected);

    let mut mutable = EventCollector::default();
    mutable.visit_expr_mut(&mut tree);
    assert_eq!(mutable.0, expected);
}

#[test]
fn visitor_walks_iteration_reduction_match_and_handler_in_semantic_order() {
    use crate::nodes::{HirForMode, HirMatchArm, HirPattern, HirReductionOp};

    let tree = expr(
        0,
        HirExpressionKind::Tuple(
            vec![
                expr(
                    1,
                    HirExpressionKind::ForRange {
                        ranges: vec![
                            expr(2, HirExpressionKind::Empty),
                            expr(3, HirExpressionKind::Empty),
                        ],
                        bindings: vec![(DefId(10), Symbol(10)), (DefId(11), Symbol(11))],
                        body: tail(4),
                        mutable: false,
                    },
                ),
                expr(
                    5,
                    HirExpressionKind::Reduction {
                        op: HirReductionOp::Sum,
                        source: Box::new(expr(6, HirExpressionKind::Empty)),
                        lockstep: Vec::new(),
                        coordinates: vec![(DefId(12), Symbol(12))],
                        walk_coordinates: Vec::new(),
                        group: Some(Box::new(expr(7, HirExpressionKind::Empty))),
                        filum: Some(crate::HirFilumDirective::Lane),
                        binding: Some((DefId(14), Symbol(14))),
                        filter: None,
                        body: Some(tail(8)),
                        identity: Some(Box::new(expr(9, HirExpressionKind::Empty))),
                        mutable: false,
                        prelude: Vec::new(),
                        raw_binding: None,
                    },
                ),
                expr(
                    10,
                    HirExpressionKind::Match {
                        scrutinees: vec![expr(11, HirExpressionKind::Empty)],
                        arms: vec![
                            HirMatchArm {
                                patterns: vec![HirPattern::Alias(
                                    DefId(15),
                                    Symbol(15),
                                    Box::new(HirPattern::Binding(DefId(16), Symbol(16))),
                                )],
                                body: expr(12, HirExpressionKind::Empty),
                                span: Span::default(),
                            },
                            HirMatchArm {
                                patterns: vec![HirPattern::TypeTest {
                                    ty: radix_types::TypeId(0),
                                    candidate: None,
                                    binding: Some((DefId(17), Symbol(17))),
                                }],
                                body: expr(13, HirExpressionKind::Empty),
                                span: Span::default(),
                            },
                        ],
                        exhaustive: true,
                    },
                ),
                expr(
                    14,
                    HirExpressionKind::If {
                        cond: Box::new(expr(15, HirExpressionKind::Empty)),
                        then_block: tail(16),
                        then_catch: Some(Box::new(HirCatch {
                            binding_def_id: DefId(18),
                            binding_name: Symbol(18),
                            binding_ty: None,
                            body: tail(17),
                            span: Span::default(),
                        })),
                        else_block: Some(tail(18)),
                    },
                ),
                expr(
                    19,
                    HirExpressionKind::Handled {
                        body: tail(20),
                        catch: Box::new(HirCatch {
                            binding_def_id: DefId(19),
                            binding_name: Symbol(19),
                            binding_ty: None,
                            body: tail(21),
                            span: Span::default(),
                        }),
                    },
                ),
                expr(
                    22,
                    HirExpressionKind::For {
                        mode: HirForMode::From,
                        coordinates: vec![(DefId(20), Symbol(20))],
                        filum: Some(crate::HirFilum {
                            mode: crate::HirFilumMode::Lane,
                            domain: 21,
                        }),
                        binding: DefId(22),
                        binding_name: Symbol(22),
                        binding_ty: None,
                        iter: Box::new(expr(23, HirExpressionKind::Empty)),
                        guard_prelude_len: 0,
                        guard: None,
                        filter: None,
                        body: tail(24),
                        mutable: false,
                    },
                ),
                expr(
                    25,
                    HirExpressionKind::ForLockstep {
                        sources: vec![
                            expr(26, HirExpressionKind::Empty),
                            expr(27, HirExpressionKind::Empty),
                        ],
                        coordinates: vec![(DefId(23), Symbol(23))],
                        bindings: vec![(DefId(24), Symbol(24)), (DefId(25), Symbol(25))],
                        guard_prelude_len: 0,
                        guard: None,
                        filter: None,
                        body: tail(28),
                        mutable: false,
                        thread: None,
                    },
                ),
                expr(
                    29,
                    HirExpressionKind::Scan {
                        op: HirReductionOp::Count,
                        total: crate::nodes::HirScanTotal::Inclusive,
                        source: Box::new(expr(30, HirExpressionKind::Empty)),
                        coordinates: vec![(DefId(26), Symbol(26))],
                        group: Some(Box::new(expr(31, HirExpressionKind::Empty))),
                        directive: crate::HirFilumDirective::Lane,
                        group_domain: None,
                        order: crate::nodes::HirSortDirection::Ascending,
                        binding: (DefId(28), Symbol(28)),
                        body: tail(32),
                    },
                ),
                expr(
                    33,
                    HirExpressionKind::Sort {
                        direction: crate::nodes::HirSortDirection::Descending,
                        source_mode: crate::nodes::HirSortSource::Values,
                        source: Box::new(expr(34, HirExpressionKind::Empty)),
                        binding: Some((DefId(29), Symbol(29))),
                        body: Some(tail(35)),
                        mutable: false,
                    },
                ),
            ],
            None,
        ),
    );

    let mut events = EventCollector::default();
    events.visit_expr(&tree);
    assert_eq!(
        events.0,
        vec![
            WalkEvent::Expr(0),
            WalkEvent::Expr(1),
            WalkEvent::Expr(2),
            WalkEvent::Expr(3),
            WalkEvent::Def(10),
            WalkEvent::Def(11),
            WalkEvent::Expr(4),
            WalkEvent::Expr(5),
            WalkEvent::Def(12),
            WalkEvent::Def(14),
            WalkEvent::Expr(6),
            WalkEvent::Expr(7),
            WalkEvent::Expr(8),
            WalkEvent::Expr(9),
            WalkEvent::Expr(10),
            WalkEvent::Expr(11),
            WalkEvent::Def(15),
            WalkEvent::Def(16),
            WalkEvent::Expr(12),
            WalkEvent::Def(17),
            WalkEvent::Expr(13),
            WalkEvent::Expr(14),
            WalkEvent::Expr(15),
            WalkEvent::Expr(16),
            WalkEvent::Def(18),
            WalkEvent::Expr(17),
            WalkEvent::Expr(18),
            WalkEvent::Expr(19),
            WalkEvent::Expr(20),
            WalkEvent::Def(19),
            WalkEvent::Expr(21),
            WalkEvent::Expr(22),
            WalkEvent::Def(20),
            WalkEvent::Def(22),
            WalkEvent::Expr(23),
            WalkEvent::Expr(24),
            WalkEvent::Expr(25),
            WalkEvent::Def(23),
            WalkEvent::Def(24),
            WalkEvent::Def(25),
            WalkEvent::Expr(26),
            WalkEvent::Expr(27),
            WalkEvent::Expr(28),
            WalkEvent::Expr(29),
            WalkEvent::Def(26),
            WalkEvent::Def(28),
            WalkEvent::Expr(30),
            WalkEvent::Expr(31),
            WalkEvent::Expr(32),
            WalkEvent::Expr(33),
            WalkEvent::Expr(34),
            WalkEvent::Def(29),
            WalkEvent::Expr(35),
        ],
    );
}

#[test]
fn visitor_walks_statement_children_and_object_keys_in_order() {
    use crate::nodes::{
        HirGuard, HirGuardClause, HirIncDec, HirIncDecOp, HirLocal, HirObjectField, HirObjectKey,
    };

    let block = HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(0),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: DefId(1),
                    name: Symbol(1),
                    ty: None,
                    init: Some(expr(1, HirExpressionKind::Empty)),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: crate::HirLocalSize::default(),
                }),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(2),
                kind: HirStatementKind::Return(Some(expr(2, HirExpressionKind::Empty))),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(3),
                kind: HirStatementKind::Break(None),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(4),
                kind: HirStatementKind::Continue(None),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(5),
                kind: HirStatementKind::Pass,
                span: Span::default(),
            },
            HirStatement {
                id: HirId(6),
                kind: HirStatementKind::IncDec(HirIncDec {
                    target: expr(3, HirExpressionKind::Empty),
                    op: HirIncDecOp::Inc,
                }),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(7),
                kind: HirStatementKind::Guard(HirGuard {
                    clauses: vec![HirGuardClause {
                        cond: expr(4, HirExpressionKind::Empty),
                        body: tail(5),
                        span: Span::default(),
                    }],
                }),
                span: Span::default(),
            },
        ],
        Some(Box::new(expr(
            6,
            HirExpressionKind::Ascribe {
                source: Box::new(expr(7, HirExpressionKind::Empty)),
                target: radix_types::TypeId(0),
                entries: Some(vec![
                    HirObjectField {
                        key: HirObjectKey::Computed(expr(8, HirExpressionKind::Empty)),
                        value: Some(expr(9, HirExpressionKind::Empty)),
                    },
                    HirObjectField {
                        key: HirObjectKey::Spread(expr(10, HirExpressionKind::Empty)),
                        value: None,
                    },
                ]),
            },
        ))),
        Span::default(),
    );

    let mut events = EventCollector::default();
    events.visit_block(&block);
    assert_eq!(
        events.0,
        vec![
            WalkEvent::Def(1),
            WalkEvent::Expr(1),
            WalkEvent::Expr(2),
            WalkEvent::Expr(3),
            WalkEvent::Expr(4),
            WalkEvent::Expr(5),
            WalkEvent::Expr(6),
            WalkEvent::Expr(7),
            WalkEvent::Expr(8),
            WalkEvent::Expr(9),
            WalkEvent::Expr(10),
        ]
    );
}

#[test]
fn targeted_jump_payloads_clone_compare_and_walk_cleanly() {
    let target = crate::HirControlTarget {
        coordinates: vec![(DefId(10), Symbol(1)), (DefId(11), Symbol(2))],
        target_id: Some(crate::ControlTargetId::Sequential(HirId(42), 1)),
    };
    let brk = HirStatement {
        id: HirId(90),
        kind: HirStatementKind::Break(Some(target.clone())),
        span: Span::default(),
    };
    let cont = HirStatement {
        id: HirId(91),
        kind: HirStatementKind::Continue(Some(crate::HirControlTarget {
            coordinates: vec![(DefId(12), Symbol(3))],
            target_id: Some(crate::ControlTargetId::Lane(HirId(50))),
        })),
        span: Span::default(),
    };
    assert_eq!(brk.clone(), brk);
    assert_ne!(brk.kind, HirStatementKind::Break(None));
    assert_ne!(cont.kind, HirStatementKind::Continue(None));
    let mut events = EventCollector::default();
    events.visit_stmt(&brk);
    events.visit_stmt(&cont);
    assert!(events.0.is_empty());
}

#[test]
fn mutable_walker_edits_each_nested_aggregate_expression() {
    use crate::nodes::{HirArrayElement, HirObjectField, HirObjectKey};

    let mut tree = expr(
        0,
        HirExpressionKind::Tuple(
            vec![
                expr(
                    1,
                    HirExpressionKind::Array(vec![
                        HirArrayElement::Expr(expr(
                            2,
                            HirExpressionKind::Literal(HirLiteral::Int(2)),
                        )),
                        HirArrayElement::Spread(expr(
                            3,
                            HirExpressionKind::Literal(HirLiteral::Int(3)),
                        )),
                        HirArrayElement::Infer(Span::default()),
                    ]),
                ),
                expr(
                    4,
                    HirExpressionKind::Ascribe {
                        source: Box::new(expr(5, HirExpressionKind::Literal(HirLiteral::Int(5)))),
                        target: radix_types::TypeId(0),
                        entries: Some(vec![HirObjectField {
                            key: HirObjectKey::Computed(expr(
                                6,
                                HirExpressionKind::Literal(HirLiteral::Int(6)),
                            )),
                            value: Some(expr(7, HirExpressionKind::Literal(HirLiteral::Int(7)))),
                        }]),
                    },
                ),
            ],
            None,
        ),
    );

    let mut marker = ExprMarker;
    marker.visit_expr_mut(&mut tree);
    let mut collector = ExprCollector { seen: Vec::new() };
    collector.visit_expr(&tree);
    assert_eq!(collector.seen, vec![99, 99, 99, 99, 99]);
}

#[test]
fn optional_and_non_null_chain_arguments_are_walked_in_order() {
    use crate::nodes::{HirArgMarker, HirCallArg, HirNonNullKind, HirOptionalChainKind};
    let arg = |id| HirCallArg {
        name: None,
        spread: false,
        marker: Some(HirArgMarker::Copy),
        expr: expr(id, HirExpressionKind::Empty),
        span: Span::default(),
    };
    let chain = expr(
        0,
        HirExpressionKind::Tuple(
            vec![
                expr(
                    1,
                    HirExpressionKind::OptionalChain(
                        Box::new(expr(2, HirExpressionKind::Empty)),
                        HirOptionalChainKind::Call(vec![arg(3), arg(4)]),
                    ),
                ),
                expr(
                    5,
                    HirExpressionKind::NonNull(
                        Box::new(expr(6, HirExpressionKind::Empty)),
                        HirNonNullKind::Call(vec![arg(7)]),
                    ),
                ),
            ],
            None,
        ),
    );
    let mut events = EventCollector::default();
    events.visit_expr(&chain);
    assert_eq!(
        events.0,
        vec![
            WalkEvent::Expr(0),
            WalkEvent::Expr(1),
            WalkEvent::Expr(2),
            WalkEvent::Expr(3),
            WalkEvent::Expr(4),
            WalkEvent::Expr(5),
            WalkEvent::Expr(6),
            WalkEvent::Expr(7),
        ]
    );
}

#[test]
fn mutable_statement_walk_rewrites_return_and_guard_children() {
    let mut block = HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(0),
                kind: HirStatementKind::Return(Some(expr(
                    1,
                    HirExpressionKind::Literal(HirLiteral::Int(1)),
                ))),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(2),
                kind: HirStatementKind::Guard(crate::nodes::HirGuard {
                    clauses: vec![crate::nodes::HirGuardClause {
                        cond: expr(3, HirExpressionKind::Literal(HirLiteral::Int(3))),
                        body: tail(4),
                        span: Span::default(),
                    }],
                }),
                span: Span::default(),
            },
        ],
        None,
        Span::default(),
    );
    let mut marker = ExprMarker;
    marker.visit_block_mut(&mut block);
    let mut collector = ExprCollector { seen: Vec::new() };
    collector.visit_block(&block);
    // The return value and the guard condition are rewritten; the guard body's
    // tail is `Vacua`, which the marker leaves alone and the collector ignores.
    assert_eq!(collector.seen, vec![99, 99]);
}

#[test]
fn shaped_conversion_carrier_walkers_visit_all_expression_children() {
    use crate::nodes::{HirShapedConversion, HirShapedConversionAssign};
    use radix_types::TypeId;

    fn literal(n: u64) -> Box<HirExpression> {
        Box::new(HirExpression {
            id: HirId(n as u32),
            kind: HirExpressionKind::Literal(HirLiteral::Int(n)),
            ty: None,
            span: Span::default(),
        })
    }
    struct Increment;
    impl HirVisitorMut for Increment {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if let HirExpressionKind::Literal(HirLiteral::Int(n)) = &mut expr.kind {
                *n += 10;
            }
            walk_expr_mut(self, expr);
        }
    }
    let mut conversion = HirShapedConversion {
        operator_span: Span::default(),
        source: literal(1),
        target_element: TypeId(0),
        params: vec![],
        recovery: Some(literal(2)),
        span: Span::default(),
    };
    let mut assignment = HirShapedConversionAssign {
        operator_span: Span::default(),
        target: literal(3),
        source: literal(4),
        params: vec![],
        recovery: Some(literal(5)),
        span: Span::default(),
    };
    let mut collector = ExprCollector { seen: vec![] };
    walk_shaped_conversion(&mut collector, &conversion);
    walk_shaped_conversion_assign(&mut collector, &assignment);
    assert_eq!(collector.seen, [1, 2, 3, 4, 5]);
    walk_shaped_conversion_mut(&mut Increment, &mut conversion);
    walk_shaped_conversion_assign_mut(&mut Increment, &mut assignment);
    let mut collector = ExprCollector { seen: vec![] };
    walk_shaped_conversion(&mut collector, &conversion);
    walk_shaped_conversion_assign(&mut collector, &assignment);
    assert_eq!(collector.seen, [11, 12, 13, 14, 15]);
    let expr = |id, kind| HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span: Span::default(),
    };
    let mut root = expr(
        6,
        HirExpressionKind::ShapedConversionAssign(HirShapedConversionAssign {
            source: Box::new(expr(
                7,
                HirExpressionKind::ShapedConversion(conversion.clone()),
            )),
            ..assignment.clone()
        }),
    );
    let mut collector = ExprCollector { seen: vec![] };
    collector.visit_expr(&root);
    assert_eq!(collector.seen, [13, 11, 12, 15]);
    Increment.visit_expr_mut(&mut root);
    let mut collector = ExprCollector { seen: vec![] };
    collector.visit_expr(&root);
    assert_eq!(collector.seen, [23, 21, 22, 25]);

    conversion.recovery = None;
    assignment.recovery = None;
    let mut collector = ExprCollector { seen: vec![] };
    walk_shaped_conversion(&mut collector, &conversion);
    walk_shaped_conversion_assign(&mut collector, &assignment);
    assert_eq!(collector.seen, [11, 13, 14]);
}
