use super::proven_index::{resolve_proven_indexes, wrap_proven_index_definitions};
use radix_kir::build::{KernelBuilder, ProgramBuilder};
use radix_kir::ir::{ArithOp, CompareOp, Constant, Expr, Place, Stmt, StorePolicy};
use radix_kir::param::{Access, AlignFact};
use radix_kir::types::{AccessWidth, ScalarType};
use radix_kir::{KernelTier, Launch, Param, Size, Target, VarId};
use std::collections::HashMap;

fn i64_value(value: i128) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value,
    })
}

fn temp_index_body(compare_use: bool, duplicate_definition: bool) -> radix_kir::Block {
    let temp = VarId(1);
    let index = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            Expr::ScalarOf("lane".into()),
            Expr::ExtentOf {
                buffer: "b".into(),
                axis: 1,
            },
        ),
        Expr::Var(VarId(0)),
    );
    let mut loop_body = vec![
        Stmt::Assign {
            var: temp,
            value: index,
        },
        Stmt::Let {
            var: VarId(2),
            value: Expr::load(
                Place::Buffer {
                    param: "b".into(),
                    index: Box::new(Expr::Var(temp)),
                },
                AccessWidth::W1,
                AlignFact::Element,
            ),
        },
    ];
    if compare_use {
        loop_body.push(Stmt::Let {
            var: VarId(3),
            value: Expr::compare(CompareOp::Eq, Expr::Var(temp), i64_value(0)),
        });
    }
    let mut body = vec![
        Stmt::Var {
            var: temp,
            ty: ScalarType::I64.into(),
        },
        Stmt::For {
            var: VarId(0),
            from: i64_value(0),
            to: i64_value(64),
            step: Size::lit(1),
            law: None,
            body: loop_body,
        },
    ];
    if duplicate_definition {
        body.insert(
            1,
            Stmt::Assign {
                var: temp,
                value: i64_value(0),
            },
        );
    }
    body
}

fn temp_index_program(body: radix_kir::Block, target: &Target) -> radix_kir::Program {
    let mut kernel = KernelBuilder::new("proven-index-temp");
    kernel.param(Param::Scalar {
        name: "lane".into(),
        ty: ScalarType::I64.into(),
    });
    kernel.param(Param::buffer("b", ScalarType::I64, Access::Read));
    for stmt in body {
        kernel.push(stmt);
    }
    let mut builder = ProgramBuilder::new("proven-index-temp", target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    builder.build()
}

fn temp_chain_body() -> (radix_kir::Block, HashMap<VarId, VarId>) {
    let body = vec![
        Stmt::Var {
            var: VarId(1),
            ty: ScalarType::I64.into(),
        },
        Stmt::Var {
            var: VarId(2),
            ty: ScalarType::I64.into(),
        },
        Stmt::For {
            var: VarId(0),
            from: i64_value(0),
            to: i64_value(64),
            step: Size::lit(1),
            law: None,
            body: vec![
                Stmt::Let {
                    var: VarId(4),
                    value: Expr::arith(
                        ArithOp::Mul,
                        Expr::ScalarOf("lane".into()),
                        Expr::ExtentOf {
                            buffer: "b".into(),
                            axis: 1,
                        },
                    ),
                },
                Stmt::Assign {
                    var: VarId(2),
                    value: Expr::Var(VarId(4)),
                },
                Stmt::Let {
                    var: VarId(5),
                    value: Expr::arith(ArithOp::Add, Expr::Var(VarId(2)), Expr::Var(VarId(0))),
                },
                Stmt::Assign {
                    var: VarId(1),
                    value: Expr::Var(VarId(5)),
                },
                Stmt::Let {
                    var: VarId(6),
                    value: Expr::load(
                        Place::Buffer {
                            param: "b".into(),
                            index: Box::new(Expr::Var(VarId(1))),
                        },
                        AccessWidth::W1,
                        AlignFact::Element,
                    ),
                },
            ],
        },
    ];
    (
        body,
        HashMap::from([(VarId(1), VarId(5)), (VarId(2), VarId(4))]),
    )
}

#[test]
fn checker_proven_temp_chain_wraps_the_intermediate_multiply() {
    let params = vec![
        Param::Scalar {
            name: "lane".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("b", ScalarType::I64, Access::Read),
    ];
    let launch = Launch::linear(Size::lit(64), Size::lit(1));
    let (body, temp_results) = temp_chain_body();
    let body =
        wrap_proven_index_definitions(body, &[VarId(1)], &temp_results, &params, Some(&launch));
    assert!(format!("{body:#?}").contains("WrapMul"));
    for target in [Target::metal(), Target::cranelift(), Target::nvptx_sm80()] {
        let program = temp_index_program(body.clone(), &target);
        assert!(
            radix_kir::capability::required(&program)
                .iter()
                .all(|requirement| requirement.feature != radix_kir::Feature::WideIntegerCarrier),
            "the proven temp chain retains a wide-carrier requirement"
        );
    }
}

#[test]
fn proven_temp_chain_with_reassigned_intermediate_stays_exact() {
    let params = vec![
        Param::Scalar {
            name: "lane".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("b", ScalarType::I64, Access::Read),
    ];
    let launch = Launch::linear(Size::lit(64), Size::lit(1));
    let (mut body, temp_results) = temp_chain_body();
    let Stmt::For {
        body: loop_body, ..
    } = &mut body[2]
    else {
        panic!("the loop remains in place")
    };
    loop_body.insert(
        2,
        Stmt::Assign {
            var: VarId(2),
            value: i64_value(0),
        },
    );
    let body =
        wrap_proven_index_definitions(body, &[VarId(1)], &temp_results, &params, Some(&launch));
    assert!(
        !format!("{body:#?}").contains("WrapMul"),
        "a reassigned intermediate must retain exact arithmetic"
    );
}

#[test]
fn proven_temp_chain_with_an_observable_intermediate_stays_exact() {
    let params = vec![
        Param::Scalar {
            name: "lane".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("b", ScalarType::I64, Access::Read),
    ];
    let launch = Launch::linear(Size::lit(64), Size::lit(1));
    let (mut body, temp_results) = temp_chain_body();
    let Stmt::For {
        body: loop_body, ..
    } = &mut body[2]
    else {
        panic!("the loop remains in place")
    };
    loop_body.push(Stmt::Let {
        var: VarId(7),
        value: Expr::compare(CompareOp::Eq, Expr::Var(VarId(2)), i64_value(0)),
    });
    let body =
        wrap_proven_index_definitions(body, &[VarId(1)], &temp_results, &params, Some(&launch));
    assert!(
        !format!("{body:#?}").contains("WrapMul"),
        "an observable intermediate must retain exact arithmetic"
    );
}

#[test]
fn proven_temp_chain_with_an_unproven_second_index_stays_exact() {
    let params = vec![
        Param::Scalar {
            name: "lane".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("b", ScalarType::I64, Access::Read),
    ];
    let launch = Launch::linear(Size::lit(64), Size::lit(1));
    let (mut body, temp_results) = temp_chain_body();
    let Stmt::For {
        body: loop_body, ..
    } = &mut body[2]
    else {
        panic!("the loop remains in place")
    };
    loop_body.push(Stmt::Let {
        var: VarId(7),
        value: Expr::load(
            Place::Buffer {
                param: "b".into(),
                index: Box::new(Expr::Var(VarId(1))),
            },
            AccessWidth::W1,
            AlignFact::Element,
        ),
    });
    let body =
        wrap_proven_index_definitions(body, &[VarId(1)], &temp_results, &params, Some(&launch));
    assert!(
        !format!("{body:#?}").contains("WrapMul"),
        "an unproven second index must retain exact arithmetic"
    );
}

#[test]
fn checker_proven_temp_index_wraps_the_single_assignment_definition() {
    let params = vec![
        Param::Scalar {
            name: "lane".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("b", ScalarType::I64, Access::Read),
    ];
    let launch = Launch::linear(Size::lit(64), Size::lit(1));
    let body = wrap_proven_index_definitions(
        temp_index_body(false, false),
        &[VarId(1)],
        &HashMap::new(),
        &params,
        Some(&launch),
    );
    let program = temp_index_program(body, &Target::metal());
    assert!(
        radix_kir::capability::required(&program)
            .iter()
            .all(|requirement| requirement.feature != radix_kir::Feature::WideIntegerCarrier),
        "a proven index temp no longer requires a wide integer carrier"
    );
}

#[test]
fn proven_temp_used_outside_an_index_is_not_wrapped() {
    let params = vec![
        Param::Scalar {
            name: "lane".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("b", ScalarType::I64, Access::Read),
    ];
    let launch = Launch::linear(Size::lit(64), Size::lit(1));
    let body = wrap_proven_index_definitions(
        temp_index_body(true, false),
        &[VarId(1)],
        &HashMap::new(),
        &params,
        Some(&launch),
    );
    let program = temp_index_program(body, &Target::metal());
    assert!(
        radix_kir::capability::required(&program)
            .iter()
            .any(|requirement| requirement.feature == radix_kir::Feature::WideIntegerCarrier),
        "an observable non-index value keeps exact arithmetic"
    );
}

#[test]
fn temp_with_an_unproven_second_index_use_is_not_wrapped() {
    let params = vec![
        Param::Scalar {
            name: "lane".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("b", ScalarType::I64, Access::Read),
    ];
    let launch = Launch::linear(Size::lit(64), Size::lit(1));
    let mut body = temp_index_body(false, false);
    let Stmt::For {
        body: loop_body, ..
    } = &mut body[1]
    else {
        panic!("the loop remains in place")
    };
    loop_body.push(Stmt::Let {
        var: VarId(4),
        value: Expr::load(
            Place::Buffer {
                param: "b".into(),
                index: Box::new(Expr::Var(VarId(1))),
            },
            AccessWidth::W1,
            AlignFact::Element,
        ),
    });
    let body =
        wrap_proven_index_definitions(body, &[VarId(1)], &HashMap::new(), &params, Some(&launch));
    let program = temp_index_program(body, &Target::metal());
    assert!(
        radix_kir::capability::required(&program)
            .iter()
            .any(|requirement| requirement.feature == radix_kir::Feature::WideIntegerCarrier),
        "every remaining read must carry the checker proof"
    );
}

#[test]
fn multiply_defined_proven_temp_is_not_wrapped() {
    let params = vec![
        Param::Scalar {
            name: "lane".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("b", ScalarType::I64, Access::Read),
    ];
    let launch = Launch::linear(Size::lit(64), Size::lit(1));
    let body = wrap_proven_index_definitions(
        temp_index_body(false, true),
        &[VarId(1)],
        &HashMap::new(),
        &params,
        Some(&launch),
    );
    let program = temp_index_program(body, &Target::metal());
    assert!(
        radix_kir::capability::required(&program)
            .iter()
            .any(|requirement| requirement.feature == radix_kir::Feature::WideIntegerCarrier),
        "multiple definitions keep exact arithmetic"
    );
}

#[test]
fn proven_temp_redefined_by_atomic_loop_or_fold_stays_exact() {
    use radix_kir::fold::{Domain, Fold, FoldOp, FoldOrder, FoldScope};
    use radix_kir::ir::{AtomicOp, MemoryOrder, Scope};

    let params = vec![
        Param::Scalar {
            name: "lane".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("b", ScalarType::I64, Access::Read),
    ];
    let launch = Launch::linear(Size::lit(64), Size::lit(1));
    let definitions = [
        Stmt::Atomic {
            op: AtomicOp::Add,
            target: Place::Buffer {
                param: "b".into(),
                index: Box::new(i64_value(0)),
            },
            value: i64_value(1),
            expected: None,
            scope: Scope::Device,
            order: MemoryOrder::Relaxed,
            result: Some(VarId(1)),
        },
        Stmt::For {
            var: VarId(1),
            from: i64_value(0),
            to: i64_value(1),
            step: Size::lit(1),
            law: None,
            body: vec![],
        },
        Stmt::Fold(Fold {
            op: FoldOp::Sum,
            ty: ScalarType::I64,
            domain: Domain {
                count: Size::lit(1),
                index: VarId(8),
                elem: Box::new(i64_value(1)),
            },
            scope: FoldScope::Serial,
            order: FoldOrder::Target,
            result: VarId(1),
        }),
    ];
    for definition in definitions {
        let mut body = temp_index_body(false, false);
        body.push(definition);
        let body = wrap_proven_index_definitions(
            body,
            &[VarId(1)],
            &HashMap::new(),
            &params,
            Some(&launch),
        );
        assert!(
            !format!("{body:#?}").contains("WrapMul"),
            "a second definition must preserve exact index arithmetic"
        );
    }
}

#[test]
fn checker_proven_tree_index_wraps_the_admitted_root_and_product_without_binding() {
    let placeholder = VarId(u32::MAX);
    let index = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            Expr::ScalarOf("lane".into()),
            Expr::ExtentOf {
                buffer: "b".into(),
                axis: 1,
            },
        ),
        Expr::Var(VarId(0)),
    );
    let body = vec![Stmt::For {
        var: VarId(0),
        from: i64_value(0),
        to: i64_value(64),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::Store {
            target: Place::Buffer {
                param: "b".into(),
                index: Box::new(Expr::Var(placeholder)),
            },
            value: i64_value(7),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        }],
    }];
    let params = vec![
        Param::Scalar {
            name: "lane".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("b", ScalarType::I64, Access::Write),
    ];

    let resolved = resolve_proven_indexes(
        body,
        vec![(placeholder, index)],
        &params,
        Some(&Launch::linear(Size::lit(64), Size::lit(1))),
    );
    let Stmt::For { body, .. } = &resolved[0] else {
        panic!("the loop remains in place")
    };
    let Stmt::Store { target, .. } = &body[0] else {
        panic!("the store remains in place")
    };
    let Place::Buffer { index, .. } = target else {
        panic!("the buffer target remains in place")
    };
    let Expr::Arith(ArithOp::WrapAdd, product, _) = index.as_ref() else {
        panic!("the proven root addition is wrapped")
    };
    assert!(
        matches!(product.as_ref(), Expr::Arith(ArithOp::WrapMul, ..)),
        "the admitted product uses the checked-index proof"
    );
    assert_eq!(resolved.len(), 1, "resolving adds no KIR statements");
}

#[test]
fn unresolved_cancelling_products_remain_exact_and_unwrapped() {
    let placeholder = VarId(u32::MAX);
    let mul = |a: &str, b: &str| {
        Expr::arith(
            ArithOp::Mul,
            Expr::ScalarOf(a.into()),
            Expr::ScalarOf(b.into()),
        )
    };
    let index = Expr::arith(ArithOp::Sub, mul("x", "y"), mul("z", "w"));
    let body = vec![Stmt::Store {
        target: Place::Buffer {
            param: "out".into(),
            index: Box::new(Expr::Var(placeholder)),
        },
        value: i64_value(1),
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    }];
    let params = ["x", "y", "z", "w"]
        .into_iter()
        .map(|name| Param::Scalar {
            name: name.into(),
            ty: ScalarType::I64.into(),
        })
        .chain(std::iter::once(Param::buffer(
            "out",
            ScalarType::I64,
            Access::Write,
        )))
        .collect::<Vec<_>>();
    let resolved = resolve_proven_indexes(body, vec![(placeholder, index)], &params, None);
    let Stmt::Store { target, .. } = &resolved[0] else {
        panic!("the store remains in place")
    };
    let Place::Buffer { index, .. } = target else {
        panic!("the buffer target remains in place")
    };
    assert!(matches!(index.as_ref(), Expr::Arith(ArithOp::WrapSub, ..)));
    assert!(!format!("{index:#?}").contains("WrapMul"));

    let target = Target::metal();
    let mut kernel = KernelBuilder::new("overflowing-index");
    for name in ["x", "y", "z", "w"] {
        kernel.param(Param::Scalar {
            name: name.into(),
            ty: ScalarType::I64.into(),
        });
    }
    kernel.param(Param::buffer("out", ScalarType::I64, Access::Write));
    for stmt in resolved {
        kernel.push(stmt);
    }
    let mut builder = ProgramBuilder::new("overflowing-index", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let program = builder.build();
    assert!(
        radix_kir::capability::required(&program)
            .iter()
            .any(|requirement| requirement.feature == radix_kir::Feature::WideIntegerCarrier),
        "the inner products that can overflow remain refused"
    );
}

#[test]
fn term_value_rejects_unbound_unused_and_forward_reads() {
    use super::proven_index::term_value_expr;
    let input = VarId(100);
    let missing = VarId(101);
    let temp = VarId(102);
    let outer = HashMap::from([(input, Expr::Var(VarId(200)))]);
    let value = Expr::Var(input);
    let block = vec![
        Stmt::Let {
            var: temp,
            value: Expr::Var(missing),
        },
        Stmt::Let {
            var: missing,
            value: i64_value(1),
        },
    ];
    assert!(term_value_expr(&block, &value, &outer, &[], &[], &HashMap::new()).is_none());
    let good = vec![Stmt::Let {
        var: temp,
        value: Expr::Var(input),
    }];
    assert!(term_value_expr(&good, &value, &outer, &[], &[], &HashMap::new()).is_some());
}

#[test]
fn branch_environment_charges_uninitialized_declarations() {
    use super::proven_index::term_value_expr;
    let mut block: Vec<_> = (0..2200)
        .map(|i| Stmt::Var {
            var: VarId(i),
            ty: radix_kir::Type::Scalar(radix_kir::ScalarType::F32),
        })
        .collect();
    block.push(Stmt::If {
        cond: radix_kir::build::expr::lit_bool(true),
        then_block: vec![],
        else_block: vec![],
    });
    let value = radix_kir::build::expr::lit_f32(1.0);
    assert!(term_value_expr(&block, &value, &HashMap::new(), &[], &[], &HashMap::new()).is_none());
}

#[test]
fn branch_assignment_must_be_definite_and_substitution_is_simultaneous() {
    use super::proven_index::{term_value_expr, term_value_over};
    let x = VarId(201);
    let y = VarId(202);
    let block = vec![
        Stmt::Var {
            var: x,
            ty: radix_kir::Type::Scalar(ScalarType::F32),
        },
        Stmt::If {
            cond: radix_kir::build::expr::lit_bool(true),
            then_block: vec![Stmt::Assign {
                var: x,
                value: radix_kir::build::expr::lit_f32(1.0),
            }],
            else_block: vec![],
        },
    ];
    assert!(
        term_value_expr(
            &block,
            &Expr::Var(x),
            &HashMap::new(),
            &[],
            &[],
            &HashMap::new()
        )
        .is_none()
    );
    let replacements =
        HashMap::from([(x, Expr::Var(y)), (y, radix_kir::build::expr::lit_f32(3.0))]);
    assert!(matches!(term_value_over(&Expr::Var(x), &replacements), Expr::Var(var) if var == y));
}

#[test]
fn safe_arithmetic_terms_literal_boundaries() {
    use super::proven_index::term_value_expr;
    let check = |op, a, b| {
        let value = Expr::arith(op, i64_value(a), i64_value(b));
        term_value_expr(&[], &value, &HashMap::new(), &[], &[], &HashMap::new()).is_some()
    };
    assert!(check(ArithOp::Add, i64::MIN as i128, 1));
    assert!(check(ArithOp::Mul, 42, -3));
    assert!(check(ArithOp::Div, -7, 3));
    assert!(check(ArithOp::Div, 7, -3));
    assert!(!check(ArithOp::Div, 1, 0));
    assert!(check(ArithOp::Rem, -7, 3));
    assert!(check(ArithOp::Rem, 7, -3));
    assert!(!check(ArithOp::Rem, 1, 0));
    assert!(!check(ArithOp::Sub, i64::MIN as i128, 1));
    assert!(!check(ArithOp::Add, u64::MAX as i128, 1));
    assert!(!check(ArithOp::Mul, u64::MAX as i128, u64::MAX as i128));
    let unknown = Expr::arith(ArithOp::Div, i64_value(1), Expr::Var(VarId(0)));
    assert!(
        term_value_expr(
            &[],
            &unknown,
            &HashMap::new(),
            &[VarId(0)],
            &[],
            &HashMap::new()
        )
        .is_none()
    );
    let unused = vec![Stmt::Let {
        var: VarId(1),
        value: Expr::arith(ArithOp::Div, i64_value(1), i64_value(0)),
    }];
    assert!(
        term_value_expr(
            &unused,
            &i64_value(1),
            &HashMap::new(),
            &[],
            &[],
            &HashMap::new()
        )
        .is_none()
    );
}

#[test]
fn safe_arithmetic_terms_remainder_ranges() {
    use super::proven_index::term_int_range;
    let x = VarId(0);
    let y = VarId(1);
    let expr = Expr::arith(ArithOp::Rem, Expr::Var(x), Expr::Var(y));
    let range = |divisor| term_int_range(&expr, &HashMap::from([(x, (-100, 100)), (y, divisor)]));
    assert_eq!(range((2, 5)), Some((0, 4)));
    assert_eq!(range((-5, -2)), Some((-4, 0)));
    assert_eq!(range((-2, 2)), None);
    assert_eq!(range((0, 5)), None);
    let unsafe_child = Expr::arith(ArithOp::Div, i64_value(1), i64_value(0));
    let expr = Expr::arith(ArithOp::Rem, unsafe_child, i64_value(3));
    assert_eq!(term_int_range(&expr, &HashMap::new()), None);
}

#[test]
fn term_fusion_discards_only_provably_dead_fault_branches() {
    use super::proven_index::term_value_expr;
    use radix_kir::build::expr::lit_bool;
    use radix_kir::ir::FaultRecord;
    let fault = Stmt::Fault(FaultRecord {
        code: radix_kir::FAULT_FATAL_ARITHMETIC,
        detail: None,
    });
    let chosen = VarId(991);
    let branch = |cond: Expr, then_block: Vec<Stmt>, else_block: Vec<Stmt>| {
        vec![
            Stmt::Var {
                var: chosen,
                ty: ScalarType::I64.into(),
            },
            Stmt::If {
                cond,
                then_block,
                else_block,
            },
        ]
    };
    let assign = || Stmt::Assign {
        var: chosen,
        value: i64_value(7),
    };
    let value = Expr::Var(chosen);
    let dead = branch(lit_bool(false), vec![fault.clone()], vec![assign()]);
    assert!(term_value_expr(&dead, &value, &HashMap::new(), &[], &[], &HashMap::new()).is_some());
    let live = branch(
        lit_bool(true),
        vec![fault.clone(), assign()],
        vec![assign()],
    );
    assert!(term_value_expr(&live, &value, &HashMap::new(), &[], &[], &HashMap::new()).is_none());
    let unknown = VarId(992);
    let conditional = branch(Expr::Var(unknown), vec![fault, assign()], vec![assign()]);
    assert!(
        term_value_expr(
            &conditional,
            &value,
            &HashMap::new(),
            &[unknown],
            &[],
            &HashMap::new()
        )
        .is_none()
    );
}

#[test]
fn term_fusion_integer_conversions_require_a_contained_range() {
    use super::proven_index::{term_int_range, term_value_expr};
    use radix_kir::build::expr::convert;
    let coordinate = VarId(993);
    let conversion = convert(Expr::Var(coordinate), ScalarType::I64);
    let safe = HashMap::from([(coordinate, (0, 2))]);
    assert_eq!(term_int_range(&conversion, &safe), Some((0, 2)));
    assert!(
        term_value_expr(&[], &conversion, &HashMap::new(), &[coordinate], &[], &safe).is_some()
    );
    let too_large = HashMap::from([(coordinate, (0, u64::MAX as i128))]);
    assert!(term_int_range(&conversion, &too_large).is_none());
    assert!(
        term_value_expr(
            &[],
            &conversion,
            &HashMap::new(),
            &[coordinate],
            &[],
            &too_large
        )
        .is_none()
    );
    let unsigned = convert(Expr::Var(coordinate), ScalarType::U64);
    let negative = HashMap::from([(coordinate, (-1, 2))]);
    assert!(
        term_value_expr(
            &[],
            &unsigned,
            &HashMap::new(),
            &[coordinate],
            &[],
            &negative
        )
        .is_none()
    );
    assert!(
        term_value_expr(
            &[],
            &conversion,
            &HashMap::new(),
            &[coordinate],
            &[],
            &HashMap::new()
        )
        .is_none()
    );
    let wrapping = Expr::Convert {
        value: Box::new(Expr::Var(coordinate)),
        to: ScalarType::I64,
        policy: StorePolicy::Wrapping,
        rounding: radix_kir::ir::Rounding::NearestEven,
    };
    assert!(term_value_expr(&[], &wrapping, &HashMap::new(), &[coordinate], &[], &safe).is_none());
}

#[test]
fn term_fusion_prunes_only_range_proven_false_fault_guards() {
    use super::proven_index::term_value_expr;
    use radix_kir::build::expr::{eq, gt, lit_u64, lt, or, select};
    use radix_kir::ir::FaultRecord;
    let coord = VarId(994);
    let value = VarId(995);
    let fault = Stmt::Fault(FaultRecord {
        code: radix_kir::FAULT_FATAL_ARITHMETIC,
        detail: None,
    });
    let guard = or(
        lt(Expr::Var(coord), lit_u64(0)),
        gt(Expr::Var(coord), lit_u64(u32::MAX as u64)),
    );
    let block = vec![Stmt::If {
        cond: guard,
        then_block: vec![fault.clone()],
        else_block: vec![],
    }];
    let safe = HashMap::from([(coord, (0, 1023))]);
    assert!(
        term_value_expr(
            &block,
            &Expr::Var(coord),
            &HashMap::new(),
            &[coord],
            &[],
            &safe
        )
        .is_some()
    );
    let partly_outside = HashMap::from([(coord, (0, u32::MAX as i128 + 1))]);
    assert!(
        term_value_expr(
            &block,
            &Expr::Var(coord),
            &HashMap::new(),
            &[coord],
            &[],
            &partly_outside
        )
        .is_none()
    );
    let always_outside = HashMap::from([(coord, (u32::MAX as i128 + 1, u32::MAX as i128 + 2))]);
    assert!(
        term_value_expr(
            &block,
            &Expr::Var(coord),
            &HashMap::new(),
            &[coord],
            &[],
            &always_outside
        )
        .is_none()
    );
    assert!(
        term_value_expr(
            &block,
            &Expr::Var(coord),
            &HashMap::new(),
            &[coord],
            &[],
            &HashMap::new()
        )
        .is_none()
    );

    let axis = select(
        eq(Expr::Var(coord), lit_u64(0)),
        lit_u64(2),
        select(eq(Expr::Var(coord), lit_u64(1)), lit_u64(4), lit_u64(8)),
    );
    let divisor_guard = vec![
        Stmt::Let {
            var: value,
            value: axis,
        },
        Stmt::If {
            cond: eq(Expr::Var(value), lit_u64(0)),
            then_block: vec![fault],
            else_block: vec![],
        },
    ];
    assert!(
        term_value_expr(
            &divisor_guard,
            &Expr::Var(value),
            &HashMap::new(),
            &[coord],
            &[],
            &safe
        )
        .is_some()
    );
}

#[test]
fn term_fusion_preserves_equal_branch_bindings_without_exponential_selects() {
    use super::proven_index::term_value_expr;
    let value = VarId(996);
    let condition = VarId(997);
    let mut block = vec![
        Stmt::Var {
            var: value,
            ty: ScalarType::I64.into(),
        },
        Stmt::Assign {
            var: value,
            value: i64_value(7),
        },
    ];
    for _ in 0..40 {
        block.push(Stmt::If {
            cond: Expr::Var(condition),
            then_block: vec![],
            else_block: vec![],
        });
    }
    let result = term_value_expr(
        &block,
        &Expr::Var(value),
        &HashMap::new(),
        &[condition],
        &[],
        &HashMap::new(),
    );
    assert_eq!(result, Some(i64_value(7)));
}

#[test]
fn term_fusion_prunes_dead_bindings_before_branch_copies() {
    use super::proven_index::term_value_expr_budget;
    let coord = VarId(1000);
    let edge = VarId(1001);
    let mut block = vec![Stmt::Var {
        var: edge,
        ty: ScalarType::I64.into(),
    }];
    // Build a chain of dead single-use temporaries derived from a branch.
    let mut prev = Expr::Var(coord);
    for step in 0..12 {
        let temp = VarId(1010 + step);
        block.push(Stmt::Let {
            var: temp,
            value: Expr::arith(ArithOp::Add, prev, i64_value(1)),
        });
        prev = Expr::Var(temp);
    }
    block.push(Stmt::If {
        cond: Expr::compare(CompareOp::Eq, Expr::Var(coord), i64_value(0)),
        then_block: vec![Stmt::Assign {
            var: edge,
            value: i64_value(2),
        }],
        else_block: vec![Stmt::Assign {
            var: edge,
            value: i64_value(4),
        }],
    });
    let mut budget = 400;
    let result = term_value_expr_budget(
        &block,
        &Expr::Var(edge),
        &HashMap::new(),
        &[coord],
        &[],
        &HashMap::from([(coord, (0, 1))]),
        &mut budget,
    );
    assert!(
        result.is_some(),
        "dead temps should not blow branch copy budget"
    );
}
