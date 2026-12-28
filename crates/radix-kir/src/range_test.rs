//! The interval facts: guarded counters, clamps, floor remainder, window words
//! and index bounds.

use super::Facts;
use crate::build::expr;
use crate::ir::{ArithOp, Axis, CompareOp, Constant, FaultRecord, Place, StorePolicy};
use crate::param::{Access, AlignFact, Param};
use crate::program::{INDEX_LIMIT, Launch};
use crate::types::{AccessWidth, Type};
use crate::{
    Block, Expr, FAULT_FATAL_ARITHMETIC, Kernel, ScalarType, Size, Stage, StageSpan, StageWork,
    Stmt, VarId,
};

fn fault() -> Stmt {
    Stmt::Fault(FaultRecord {
        code: FAULT_FATAL_ARITHMETIC,
        detail: None,
    })
}

fn var(id: u32) -> Expr {
    Expr::Var(VarId(id))
}

fn i64_lit(value: i128) -> Expr {
    expr::lit_int(ScalarType::I64, value)
}

fn params() -> Vec<Param> {
    vec![
        Param::Scalar {
            name: "wide".to_owned(),
            ty: Type::Scalar(ScalarType::I64),
        },
        Param::Scalar {
            name: "narrow".to_owned(),
            ty: Type::Scalar(ScalarType::I32),
        },
    ]
}

fn lane() -> Expr {
    expr::add(
        expr::mul(expr::group_x(), expr::group_size_x()),
        expr::thread_x(),
    )
}

fn min_of(a: Expr, b: Expr) -> Expr {
    Expr::Select {
        cond: Box::new(Expr::compare(CompareOp::Lt, a.clone(), b.clone())),
        then: Box::new(a),
        otherwise: Box::new(b),
    }
}

fn max_of(a: Expr, b: Expr) -> Expr {
    Expr::Select {
        cond: Box::new(Expr::compare(CompareOp::Gt, a.clone(), b.clone())),
        then: Box::new(a),
        otherwise: Box::new(b),
    }
}

/// `v0 = 0; v1 = limit; loop { c = v0 < v1; b = c; if b { v7 = step; v4 = v0 + v7; v0 = v4 } else { break } }`
fn counted(limit: Expr, step: Expr) -> Block {
    let guarded = vec![
        Stmt::Let {
            var: VarId(7),
            value: step,
        },
        Stmt::Let {
            var: VarId(4),
            value: expr::add(var(0), var(7)),
        },
        Stmt::Assign {
            var: VarId(0),
            value: var(4),
        },
    ];
    vec![
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(0),
        },
        Stmt::Assign {
            var: VarId(1),
            value: limit,
        },
        Stmt::Loop {
            body: vec![
                Stmt::Let {
                    var: VarId(2),
                    value: Expr::compare(CompareOp::Lt, var(0), var(1)),
                },
                Stmt::Assign {
                    var: VarId(3),
                    value: var(2),
                },
                Stmt::If {
                    cond: var(3),
                    then_block: guarded,
                    else_block: vec![Stmt::Break],
                },
            ],
        },
    ]
}

#[test]
fn a_product_of_distinct_extents_obeys_the_dispatch_index_domain() {
    let extent = |buffer: &str, axis| Expr::ExtentOf {
        buffer: buffer.to_owned(),
        axis,
    };
    let e0 = expr::convert(extent("a", 0), ScalarType::U32);
    let e1 = expr::convert(extent("a", 1), ScalarType::U32);
    let product = Expr::Arith(ArithOp::Mul, Box::new(e0), Box::new(e1));
    let mut facts = Facts::standalone();
    assert_eq!(
        facts.range(&product),
        (Some(1), Some(i128::from(INDEX_LIMIT)))
    );
    assert!(facts.proven_in(&product, 1, i128::from(INDEX_LIMIT)));
}

#[test]
fn a_lane_quotient_times_its_positive_stride_stays_below_the_lane() {
    let stride = expr::convert(
        Expr::ExtentOf {
            buffer: "a".to_owned(),
            axis: 1,
        },
        ScalarType::I64,
    );
    let lane = expr::add(
        expr::mul(expr::group_x(), expr::group_size_x()),
        expr::thread_x(),
    );
    let product = expr::mul(expr::div(lane.clone(), stride.clone()), stride);
    let launch = Launch::linear(Size::lit(INDEX_LIMIT), Size::lit(1));
    let mut facts = Facts::analyze(&Block::new(), &params(), Some(&launch));
    let lane_high = facts.range(&lane).1.expect("the dispatch lane is bounded");
    assert_eq!(facts.range(&product), (Some(0), Some(lane_high)));
}

#[test]
fn a_lane_quotient_through_let_aliases_times_its_stride_stays_below_the_lane() {
    let stride = expr::convert(
        Expr::ExtentOf {
            buffer: "a".to_owned(),
            axis: 1,
        },
        ScalarType::I64,
    );
    let lane = expr::convert(lane(), ScalarType::I64);
    let block = vec![
        Stmt::Let {
            var: VarId(9),
            value: stride,
        },
        Stmt::Let {
            var: VarId(10),
            value: expr::div(lane.clone(), var(9)),
        },
        Stmt::Let {
            var: VarId(11),
            value: var(10),
        },
    ];
    let product = expr::mul(var(11), var(9));
    let launch = Launch::linear(Size::lit(INDEX_LIMIT), Size::lit(1));
    let mut facts = Facts::analyze(&block, &params(), Some(&launch));
    let lane_high = facts.range(&lane).1.expect("the dispatch lane is bounded");
    assert_eq!(facts.range(&product), (Some(0), Some(lane_high)));
    assert!(facts.proven_in(&product, i64::MIN as i128, i64::MAX as i128));
}

#[test]
fn a_mutable_stride_does_not_preserve_a_lane_quotient_relation() {
    let lane = expr::convert(lane(), ScalarType::I64);
    let block = vec![
        Stmt::Var {
            var: VarId(9),
            ty: ScalarType::I64.into(),
        },
        Stmt::Assign {
            var: VarId(9),
            value: expr::convert(
                Expr::ExtentOf {
                    buffer: "a".to_owned(),
                    axis: 1,
                },
                ScalarType::I64,
            ),
        },
        Stmt::Let {
            var: VarId(10),
            value: expr::div(lane, var(9)),
        },
        Stmt::Assign {
            var: VarId(9),
            value: expr::scalar_of("wide"),
        },
    ];
    let product = expr::mul(var(10), var(9));
    let launch = Launch::linear(Size::lit(INDEX_LIMIT), Size::lit(1));
    let mut facts = Facts::analyze(&block, &params(), Some(&launch));
    assert!(!facts.proven_in(&product, i64::MIN as i128, i64::MAX as i128));
}

#[test]
fn an_extent_product_through_single_definition_aliases_keeps_the_dispatch_bound() {
    let extent = |axis| Expr::ExtentOf {
        buffer: "a".to_owned(),
        axis,
    };
    let block = vec![
        Stmt::Let {
            var: VarId(10),
            value: expr::convert(extent(0), ScalarType::U32),
        },
        Stmt::Let {
            var: VarId(11),
            value: expr::convert(extent(1), ScalarType::U32),
        },
    ];
    let product = Expr::Arith(ArithOp::Mul, Box::new(var(10)), Box::new(var(11)));
    let mut facts = Facts::analyze(&block, &params(), None);
    assert_eq!(
        facts.range(&product),
        (Some(1), Some(i128::from(INDEX_LIMIT)))
    );
}

#[test]
fn an_extent_product_requires_distinct_axes_of_the_same_buffer() {
    let extent = |buffer: &str, axis| Expr::ExtentOf {
        buffer: buffer.to_owned(),
        axis,
    };
    let cases = [
        (extent("a", 0), extent("a", 0)),
        (extent("a", 0), extent("b", 1)),
    ];
    for (left, right) in cases {
        let product = Expr::Arith(ArithOp::Mul, Box::new(left), Box::new(right));
        let mut facts = Facts::standalone();
        assert_eq!(
            facts.range(&product),
            (Some(1), Some(i128::from(INDEX_LIMIT).pow(2)))
        );
        assert!(!facts.proven_in(&product, 1, i128::from(INDEX_LIMIT)));
    }
}

#[test]
fn a_narrowing_conversion_does_not_hide_an_extent_product() {
    let extent = |axis| Expr::ExtentOf {
        buffer: "a".to_owned(),
        axis,
    };
    let narrowed = |value| {
        expr::convert_with(
            value,
            ScalarType::U32,
            StorePolicy::Plain,
            crate::ir::Rounding::NearestEven,
        )
    };
    let product = Expr::Arith(
        ArithOp::Mul,
        Box::new(narrowed(extent(0))),
        Box::new(narrowed(extent(1))),
    );
    let mut facts = Facts::standalone();
    assert!(facts.proven_in(&product, 1, i128::from(INDEX_LIMIT)));
}

#[test]
fn an_extent_seeded_guarded_counter_is_not_a_single_extent_alias() {
    let extent = Expr::ExtentOf {
        buffer: "a".to_owned(),
        axis: 0,
    };
    let block = vec![
        Stmt::Assign {
            var: VarId(0),
            value: expr::convert(extent, ScalarType::I64),
        },
        Stmt::Loop {
            body: vec![Stmt::If {
                cond: Expr::compare(CompareOp::Lt, var(0), expr::scalar_of("wide")),
                then_block: vec![
                    Stmt::Let {
                        var: VarId(4),
                        value: expr::add(var(0), i64_lit(1)),
                    },
                    Stmt::Store {
                        target: Place::Buffer {
                            param: "out".to_owned(),
                            index: Box::new(i64_lit(0)),
                        },
                        value: i64_lit(0),
                        width: AccessWidth::W1,
                        policy: StorePolicy::Plain,
                        align: AlignFact::Element,
                    },
                    Stmt::Assign {
                        var: VarId(0),
                        value: var(4),
                    },
                ],
                else_block: vec![Stmt::Break],
            }],
        },
    ];
    let product = Expr::Arith(
        ArithOp::Mul,
        Box::new(var(0)),
        Box::new(Expr::ExtentOf {
            buffer: "a".to_owned(),
            axis: 1,
        }),
    );
    let mut facts = Facts::analyze(&block, &params(), None);
    assert_eq!(facts.range(&var(0)).1, Some(i64::MAX as i128 + 1));
    assert!(!facts.proven_in(&product, 1, i128::from(INDEX_LIMIT)));
}

#[test]
fn a_guarded_counter_keeps_local_aliases_across_a_store() {
    let mut block = counted(i64_lit(8), i64_lit(1));
    let Stmt::Loop { body } = &mut block[2] else {
        unreachable!();
    };
    let Stmt::If { then_block, .. } = &mut body[2] else {
        unreachable!();
    };
    then_block.insert(
        2,
        Stmt::Store {
            target: Place::Buffer {
                param: "out".to_owned(),
                index: Box::new(i64_lit(0)),
            },
            value: i64_lit(0),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: AlignFact::Element,
        },
    );
    let mut facts = Facts::analyze(&block, &params(), None);
    assert_eq!(facts.range(&var(0)), (Some(0), Some(9)));
}

fn guarded_alias_updates(updates: Block) -> Block {
    vec![
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(0),
        },
        Stmt::Assign {
            var: VarId(4),
            value: expr::scalar_of("wide"),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Lt, var(0), i64_lit(8)),
            then_block: updates,
            else_block: vec![],
        },
    ]
}

#[test]
fn a_guarded_counter_alias_does_not_follow_a_later_redefinition() {
    for chained in [false, true] {
        let mut updates = vec![Stmt::Let {
            var: VarId(5),
            value: var(4),
        }];
        if chained {
            updates.push(Stmt::Let {
                var: VarId(6),
                value: var(5),
            });
        }
        updates.extend([
            Stmt::Assign {
                var: VarId(4),
                value: expr::add(var(0), i64_lit(1)),
            },
            Stmt::Assign {
                var: VarId(0),
                value: if chained { var(6) } else { var(5) },
            },
        ]);
        let block = guarded_alias_updates(updates);
        let mut facts = Facts::analyze(&block, &params(), None);
        assert!(!facts.proven_in(&var(0), 0, 9), "chained={chained}");
        assert!(!facts.proven_in(
            &expr::add(var(0), i64_lit(1)),
            i64::MIN as i128,
            i64::MAX as i128,
        ));
    }
}

#[test]
fn a_guarded_counter_alias_keeps_the_step_captured_before_redefinition() {
    let block = guarded_alias_updates(vec![
        Stmt::Assign {
            var: VarId(4),
            value: expr::add(var(0), i64_lit(100)),
        },
        Stmt::Let {
            var: VarId(5),
            value: var(4),
        },
        Stmt::Assign {
            var: VarId(4),
            value: expr::add(var(0), i64_lit(1)),
        },
        Stmt::Assign {
            var: VarId(0),
            value: var(5),
        },
    ]);
    let mut facts = Facts::analyze(&block, &params(), None);
    assert_eq!(facts.range(&var(0)), (Some(0), Some(108)));
}

#[test]
fn a_guarded_counter_redefinition_does_not_keep_an_obsolete_step() {
    let block = guarded_alias_updates(vec![
        Stmt::Assign {
            var: VarId(4),
            value: expr::add(var(0), i64_lit(1)),
        },
        Stmt::Assign {
            var: VarId(4),
            value: expr::scalar_of("wide"),
        },
        Stmt::Assign {
            var: VarId(0),
            value: var(4),
        },
    ]);
    let mut facts = Facts::analyze(&block, &params(), None);
    assert!(!facts.proven_in(&var(0), 0, 9));
}

#[test]
fn a_counter_stepped_under_its_own_test_stays_below_the_limit_plus_a_step() {
    let block = counted(i64_lit(4), i64_lit(1));
    let mut facts = Facts::analyze(&block, &params(), None);
    assert_eq!(facts.range(&var(0)), (Some(0), Some(5)));
    // A narrow limit bounds it too.
    let block = counted(
        expr::convert(expr::scalar_of("narrow"), ScalarType::I64),
        i64_lit(2),
    );
    let mut facts = Facts::analyze(&block, &params(), None);
    assert_eq!(
        facts.range(&var(0)),
        (Some(0), Some(i128::from(i32::MAX) + 2))
    );
    // A full-width limit bounds nothing, and a non-positive step is not the
    // guarded counter.
    for block in [
        counted(
            expr::convert(expr::scalar_of("wide"), ScalarType::I64),
            i64_lit(1),
        ),
        counted(i64_lit(4), i64_lit(0)),
        counted(i64_lit(4), i64_lit(-1)),
    ] {
        let mut facts = Facts::analyze(&block, &params(), None);
        let (_, high) = facts.range(&var(0));
        assert!(
            high.is_none_or(|high| high.unsigned_abs() > 1 << 53),
            "{high:?}"
        );
    }
}

#[test]
fn a_guarded_counter_with_several_sequential_steps_stays_within_the_total_step() {
    let mut then_block = Vec::new();
    for step in 0..4_u32 {
        let value = VarId(10 + step);
        then_block.push(Stmt::Let {
            var: value,
            value: expr::add(var(0), i64_lit(1)),
        });
        then_block.push(Stmt::Assign {
            var: VarId(0),
            value: var(value.0),
        });
    }
    let block = vec![
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(0),
        },
        Stmt::Loop {
            body: vec![
                Stmt::Let {
                    var: VarId(1),
                    value: Expr::compare(CompareOp::Lt, var(0), i64_lit(8)),
                },
                Stmt::If {
                    cond: var(1),
                    then_block,
                    else_block: vec![Stmt::Break],
                },
            ],
        },
    ];
    let mut facts = Facts::analyze(&block, &params(), None);
    assert_eq!(facts.range(&var(0)), (Some(0), Some(12)));
    let next = expr::add(var(0), i64_lit(1));
    assert!(facts.proven_in(&next, i64::MIN as i128, i64::MAX as i128));
}

#[test]
fn a_clamp_bounds_a_value_that_has_no_bound_of_its_own() {
    let wide = expr::convert(expr::scalar_of("wide"), ScalarType::I64);
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    let clamped = min_of(i64_lit(31), max_of(i64_lit(0), wide.clone()));
    assert_eq!(facts.range(&clamped), (Some(0), Some(31)));
    assert!(facts.proven_in(&clamped, 0, 31));
    // The boundary is reached by the other arm, not the strict branch.
    assert_eq!(facts.range(&min_of(wide.clone(), i64_lit(31))).1, Some(31));
    assert_eq!(facts.range(&max_of(wide.clone(), i64_lit(0))).0, Some(0));

    // One side alone leaves the other end unknown.
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    assert_eq!(
        facts.range(&max_of(i64_lit(0), wide.clone())),
        (Some(0), Some(i128::from(i64::MAX)))
    );
    assert_eq!(
        facts.range(&min_of(i64_lit(31), wide)),
        (Some(i128::from(i64::MIN)), Some(31))
    );
}

#[test]
fn a_narrowing_conversion_bounds_a_remainder_through_its_range() {
    // The lane lowering writes `(x % n)` with both operands converted to
    // `u32`. The divisor's bound is the conversion's own range, not the value
    // it converts, so a remainder over conversions is still bounded.
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    let divisor = expr::convert(i64_lit(16), ScalarType::U32);
    assert_eq!(facts.range(&divisor), (Some(16), Some(16)));
    assert_eq!(facts.bound(&divisor), Some(16));
    let remainder = expr::rem(expr::convert(lane(), ScalarType::U32), divisor);
    assert_eq!(facts.range(&remainder), (Some(0), Some(15)));
    assert_eq!(facts.bound(&remainder), Some(15));
    assert!(facts.bound(&remainder).is_some_and(|b| b <= 1 << 53));
}

#[test]
fn a_floored_remainder_is_bounded_by_its_divisor_alone() {
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    let divisor = (1_i128 << 55) + (1_i128 << 32) + (1_i128 << 31);
    assert_eq!(
        facts.range(&expr::rem(i64_lit(-1), i64_lit(divisor))),
        (Some(0), Some(divisor - 1))
    );
    assert_eq!(
        facts.range(&expr::rem(lane(), i64_lit(1 << 20))),
        (Some(0), Some((1 << 20) - 1))
    );
    // The remainder takes the divisor's sign: `-1 % -11` is `-10`.
    assert_eq!(
        facts.range(&expr::rem(i64_lit(-1), i64_lit(-11))),
        (Some(-10), Some(0))
    );
    // A small dividend says nothing about a full-width divisor's remainder.
    let wide = expr::convert(expr::scalar_of("wide"), ScalarType::I64);
    let remainder = expr::rem(i64_lit(-1), wide);
    assert!(!facts.proven_in(&remainder, -(1 << 53), 1 << 53));
    let (low, high) = facts.range(&remainder);
    assert!(low.is_some() && high.is_some());
}

#[test]
fn both_lane_window_words_are_u32_words() {
    let word = |lane| expr::extract(expr::range_of("lanes"), lane);
    for lane in [0, 1] {
        let mut facts = Facts::analyze(&Block::new(), &params(), None);
        assert_eq!(
            facts.range(&word(lane)),
            (Some(0), Some(i128::from(u32::MAX)))
        );
        assert!(facts.bound(&word(lane)).is_some_and(|b| b <= 1 << 32));
    }
    // The lane a spanned launch builds is `first + position`, still exact in
    // binary64 for every literal launch the printers emit.
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    let spanned = expr::add(
        expr::convert(word(0), ScalarType::I64),
        expr::convert(lane(), ScalarType::I64),
    );
    let (low, high) = facts.range(&spanned);
    assert_eq!(low, Some(0));
    assert!(high.is_some_and(|high| high < (1_i128 << 53)));
    assert!(facts.bound(&spanned).is_some_and(|b| b < (1 << 53)));
}

#[test]
fn extents_are_nonzero_and_a_lane_index_is_inside_them() {
    let launch = Launch::linear(Size::lit(64), Size::lit(64));
    let extent = expr::extent_of("x", 0);
    let mut facts = Facts::analyze(&Block::new(), &params(), Some(&launch));
    assert_eq!(
        facts.range(&extent),
        (Some(1), Some(i128::from(INDEX_LIMIT)))
    );
    assert!(facts.proven_nonzero(&extent));
    // An extent is known only to be at least one, so it proves no lane index
    // inside it.
    assert!(!facts.proven_index(&lane(), &extent));
    assert!(!facts.proven_index(&expr::div(lane(), i64_lit(2)), &extent));
    // A literal extent bounds the lane, which the launch bounds.
    assert!(facts.proven_index(&lane(), &i64_lit(4096)));
    assert!(!facts.proven_index(&lane(), &i64_lit(4095)));
    assert!(!facts.proven_index(
        &expr::add(lane(), i64_lit(i128::from(INDEX_LIMIT))),
        &i64_lit(i128::from(INDEX_LIMIT))
    ));

    // The guarded divisor the lowering writes for a run-time extent.
    let guarded = Expr::Select {
        cond: Box::new(Expr::compare(CompareOp::Eq, extent.clone(), i64_lit(0))),
        then: Box::new(i64_lit(1)),
        otherwise: Box::new(extent),
    };
    assert!(facts.proven_nonzero(&guarded));
    let literal_zero = Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value: 0,
    });
    assert!(!facts.proven_nonzero(&literal_zero));
    // The same syntactic guard proves under the standalone facts too.
    let mut facts = Facts::standalone();
    assert!(facts.proven_nonzero(&guarded));
}

#[test]
fn a_counted_for_loop_variable_lies_between_its_limits() {
    let block = vec![Stmt::For {
        var: VarId(2),
        from: i64_lit(-3),
        to: i64_lit(1000),
        step: Size::lit(1),
        law: None,
        body: vec![],
    }];
    let mut facts = Facts::analyze(&block, &params(), None);
    assert_eq!(facts.range(&var(2)), (Some(-3), Some(1000)));
}

#[test]
fn each_group_size_uses_its_own_axis() {
    let launch = Launch {
        workgroup: [Size::lit(32), Size::lit(16), Size::lit(4)],
        grid: [Size::lit(7), Size::lit(3), Size::lit(2)],
    };
    let mut facts = Facts::analyze(&Block::new(), &params(), Some(&launch));
    assert_eq!(facts.range(&expr::group_size(Axis::X)), (Some(1), Some(32)));
    assert_eq!(facts.range(&expr::group_size(Axis::Y)), (Some(1), Some(16)));
    assert_eq!(facts.range(&expr::group_size(Axis::Z)), (Some(1), Some(4)));
    // Without a literal launch, each axis keeps the target's generic limit.
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    for axis in [Axis::X, Axis::Y, Axis::Z] {
        assert_eq!(facts.range(&expr::group_size(axis)), (Some(1), Some(1024)));
    }
}

#[test]
fn an_int_dot_adds_four_lane_products_to_its_accumulator() {
    let corners = [0, 0x8080_8080, 0xffff_ffff];
    let flags = [(false, false), (false, true), (true, false), (true, true)];
    // The lane-sum ends are tight: corner words reach both.
    let mut seen_low = 0_i128;
    let mut seen_high = 0_i128;
    for a in corners {
        for b in corners {
            for (a_signed, b_signed) in flags {
                let value = crate::semantics::int_dot(a, b, 0, a_signed, b_signed);
                seen_low = seen_low.min(value);
                seen_high = seen_high.max(value);
            }
        }
    }
    assert_eq!(seen_low, -130_560);
    assert_eq!(seen_high, 260_100);

    // A zero accumulator moves the lane sum exactly.
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    let dot = expr::int_dot(
        expr::lit_u32(0xffff_ffff),
        expr::lit_u32(0xffff_ffff),
        expr::lit_i32(0),
        false,
        false,
    );
    assert_eq!(facts.range(&dot), (Some(seen_low), Some(seen_high)));

    // An accumulator at the end of its type passes it: the result is not an
    // `i32`, so the plain `i32` range does not hold it.
    let dot = expr::int_dot(
        expr::lit_u32(0x8080_8080),
        expr::lit_u32(0xffff_ffff),
        expr::scalar_of("narrow"),
        true,
        false,
    );
    let (low, high) = facts.range(&dot);
    assert_eq!(
        (low, high),
        (
            Some(i128::from(i32::MIN) + seen_low),
            Some(i128::from(i32::MAX) + seen_high)
        )
    );
    assert!(!facts.proven_in(&dot, i128::from(i32::MIN), i128::from(i32::MAX)));
    let magnitude = low
        .unwrap()
        .unsigned_abs()
        .max(high.unwrap().unsigned_abs());
    assert!(
        facts
            .bound(&dot)
            .is_some_and(|bound| bound >= magnitude && bound < 1 << 53)
    );
}

#[test]
fn a_mulhi_range_covers_its_unsigned_word() {
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    let product = expr::mul_hi(i64_lit(-1), i64_lit(-1));
    assert_eq!(
        facts.range(&product),
        (Some(-(1_i128 << 63)), Some((1_i128 << 64) - 1))
    );
}

/// A variable whose every assignment is followed by a range check that ends
/// the thread is bounded by that check, even where its definition is not.
#[test]
fn a_range_checked_variable_is_bounded_by_its_check_alone() {
    let check = |low: i128, high: i128| {
        Expr::Arith(
            ArithOp::Or,
            Box::new(Expr::compare(CompareOp::Lt, var(0), i64_lit(low))),
            Box::new(Expr::compare(CompareOp::Gt, var(0), i64_lit(high))),
        )
    };
    let body = |then_block: Block| {
        vec![
            Stmt::Assign {
                var: VarId(0),
                value: expr::scalar_of("wide"),
            },
            Stmt::If {
                cond: check(-(1 << 31), (1 << 31) - 1),
                then_block,
                else_block: Vec::new(),
            },
        ]
    };
    let mut facts = Facts::analyze(&body(vec![fault()]), &params(), None);
    assert_eq!(facts.bound(&var(0)), Some(1 << 31));
    // A check that does not end the thread bounds nothing, and a checked
    // variable assigned again leaves the range behind.
    let mut facts = Facts::analyze(&body(Vec::new()), &params(), None);
    assert_eq!(facts.bound(&var(0)), Some(1 << 63));
    let mut reassigned = body(vec![fault()]);
    reassigned.push(Stmt::Assign {
        var: VarId(0),
        value: expr::scalar_of("wide"),
    });
    let mut facts = Facts::analyze(&reassigned, &params(), None);
    assert!(!facts.proven_in(&var(0), -(1 << 31), (1 << 31) - 1));
}

/// A read buffer of `u8` cells beside the usual scalars, the quant-weight
/// shape the lane lowering masks.
fn cell_params() -> Vec<Param> {
    let mut params = params();
    params.push(Param::Buffer {
        name: "cells".to_owned(),
        elem: ScalarType::U8.into(),
        access: Access::Read,
        align: AlignFact::Element,
    });
    params
}

#[test]
fn a_bit_and_with_a_constant_mask_clears_the_high_bits() {
    // An unknown signed integer under a literal mask: the mask bounds it,
    // and the bound is what the exact-integer-to-`f32` proof needs.
    let masked = expr::bit_and(
        expr::convert(expr::scalar_of("wide"), ScalarType::I64),
        i64_lit(65535),
    );
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    assert_eq!(facts.range(&masked), (Some(0), Some(65535)));
    assert_eq!(facts.bound(&masked), Some(65535));
}

#[test]
fn a_mask_wrapped_in_an_integer_conversion_is_a_mask() {
    // `cell ∧ (15 ∷ u8)`: the mask lowers to a convert of a constant, and
    // still bounds the bit-and whatever the other operand is.
    let masked = expr::bit_and(
        expr::convert(expr::scalar_of("wide"), ScalarType::I64),
        expr::convert(i64_lit(15), ScalarType::U64),
    );
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    assert_eq!(facts.range(&masked), (Some(0), Some(15)));
    assert_eq!(facts.bound(&masked), Some(15));
}

#[test]
fn a_bit_and_of_two_non_negative_ranges_takes_the_smaller_top() {
    // A `u8` cell under a `u32` scalar: no constant operand, both ranges
    // non-negative, and the result is at most either operand.
    let masked = expr::bit_and(
        expr::load(expr::buffer_at("cells", i64_lit(0))),
        expr::convert(expr::scalar_of("wide"), ScalarType::U32),
    );
    let mut facts = Facts::analyze(&Block::new(), &cell_params(), None);
    assert_eq!(facts.range(&masked), (Some(0), Some(255)));
    assert_eq!(facts.bound(&masked), Some(255));
}

#[test]
fn a_bit_and_without_a_known_operand_sign_stays_unbounded() {
    let signed = expr::convert(expr::scalar_of("wide"), ScalarType::I64);
    let masked = expr::bit_and(
        signed.clone(),
        expr::convert(expr::scalar_of("narrow"), ScalarType::I32),
    );
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    assert_eq!(facts.range(&masked), (None, None));
    assert_eq!(facts.bound(&masked), None);
    // A negative constant states no mask either.
    let masked = expr::bit_and(signed, i64_lit(-1));
    assert_eq!(facts.range(&masked), (None, None));
    assert_eq!(facts.bound(&masked), None);
}

#[test]
fn ranged_store_policy_conversions_narrow_facts_to_declared_bounds() {
    use crate::ir::RangeStorePolicy;
    let wide = expr::scalar_of("wide");
    let mut facts = Facts::analyze(&Block::new(), &params(), None);

    let trapping = expr::convert_with(
        wide.clone(),
        ScalarType::I32,
        StorePolicy::Ranged {
            policy: RangeStorePolicy::Trapping,
            lo: -2,
            hi: 5,
        },
        crate::ir::Rounding::NearestEven,
    );
    assert_eq!(facts.range(&trapping), (Some(-2), Some(5)));
    assert_eq!(facts.bound(&trapping), Some(5));

    let saturating = expr::convert_with(
        expr::add(expr::convert(wide.clone(), ScalarType::I64), i64_lit(1)),
        ScalarType::I32,
        StorePolicy::Ranged {
            policy: RangeStorePolicy::Saturating,
            lo: 0,
            hi: 7,
        },
        crate::ir::Rounding::NearestEven,
    );
    assert_eq!(facts.range(&saturating), (Some(0), Some(7)));

    let wrapping = expr::convert_with(
        wide,
        ScalarType::U32,
        StorePolicy::Ranged {
            policy: RangeStorePolicy::Wrapping,
            lo: 2,
            hi: 9,
        },
        crate::ir::Rounding::NearestEven,
    );
    assert_eq!(facts.range(&wrapping), (Some(2), Some(9)));
}

#[test]
fn seeded_ranged_conversions_bound_remainders() {
    use crate::ir::RangeStorePolicy;

    let wide = expr::scalar_of("wide");
    let assumptions = vec![
        Expr::compare(CompareOp::Ge, wide.clone(), i64_lit(2)),
        Expr::compare(CompareOp::Le, wide.clone(), i64_lit(6)),
    ];
    let mut facts = Facts::analyze_with_assumptions(&Block::new(), &params(), None, &assumptions);
    let convert = |policy| {
        expr::convert_with(
            wide.clone(),
            ScalarType::I32,
            StorePolicy::Ranged {
                policy,
                lo: 1,
                hi: 9,
            },
            crate::ir::Rounding::NearestEven,
        )
    };
    let checked = convert(RangeStorePolicy::Trapping);
    assert_eq!(facts.range(&checked), (Some(2), Some(6)));
    assert_eq!(facts.range(&expr::rem(lane(), checked)), (Some(0), Some(5)));

    // Wrapping may change the value, so the input assumptions cannot narrow it.
    let wrapped = convert(RangeStorePolicy::Wrapping);
    assert_eq!(facts.range(&wrapped), (Some(1), Some(9)));
    assert_eq!(facts.range(&expr::rem(lane(), wrapped)), (Some(0), Some(8)));
}

#[test]
fn if_guard_bounds_lane_below_symbolic_extent_product() {
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    let lane_u64 = lane();
    let extent_limit = expr::mul(expr::extent_of("x", 0), expr::extent_of("x", 1));
    assert_eq!(
        facts.range(&extent_limit),
        (Some(1), Some(i128::from(INDEX_LIMIT)))
    );

    let unguarded = facts.range(&lane_u64);
    assert!(
        unguarded.1.is_some_and(|hi| hi > i128::from(INDEX_LIMIT)),
        "unguarded symbolic lane should exceed INDEX_LIMIT: {unguarded:?}"
    );

    let cond = Expr::compare(CompareOp::Ge, lane_u64.clone(), extent_limit);
    let mark = facts.push_if_guard(&cond, false);
    assert_eq!(
        facts.range(&lane_u64),
        (Some(0), Some(i128::from(INDEX_LIMIT) - 1))
    );
    facts.pop_guards(mark);
    assert_eq!(facts.range(&lane_u64), unguarded);
}

#[test]
fn inner_counted_loop_preserves_invariant_locals_params_coordinates_and_guards() {
    let launch = Launch {
        workgroup: [Size::lit(64), Size::lit(1), Size::lit(1)],
        grid: [Size::lit(4), Size::lit(1), Size::lit(1)],
    };
    let mut block = vec![
        // Immutable `let` local and single-assigned `Assign` local (as emitted for Faber `let` slots).
        Stmt::Let {
            var: VarId(10),
            value: expr::convert(expr::scalar_of("narrow"), ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(11),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(11),
            value: expr::convert(expr::scalar_of("wide"), ScalarType::I64),
        },
        // Range-checked local not mutated by the inner loop.
        Stmt::Var {
            var: VarId(12),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(12),
            value: expr::scalar_of("wide"),
        },
        Stmt::If {
            cond: Expr::Arith(
                ArithOp::Or,
                Box::new(Expr::compare(CompareOp::Lt, var(12), i64_lit(0))),
                Box::new(Expr::compare(CompareOp::Gt, var(12), i64_lit(7))),
            ),
            then_block: vec![fault()],
            else_block: Vec::new(),
        },
    ];
    // Inner `Stmt::For` loop and inner counted `Stmt::Loop` that do not mutate v10, v11, or v12.
    block.push(Stmt::For {
        var: VarId(20),
        from: i64_lit(0),
        to: i64_lit(8),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::Store {
            target: Place::Buffer {
                param: "out".to_owned(),
                index: Box::new(var(20)),
            },
            value: var(12),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: AlignFact::Element,
        }],
    });
    block.extend(counted(i64_lit(8), i64_lit(1)));

    let mut facts = Facts::analyze(&block, &params(), Some(&launch));

    // Push dominating guards before entering the inner loop, then query after it.
    let guard_let = Expr::Arith(
        ArithOp::And,
        Box::new(Expr::compare(CompareOp::Ge, var(10), i64_lit(0))),
        Box::new(Expr::compare(CompareOp::Lt, var(10), i64_lit(16))),
    );
    let guard_assign = Expr::Arith(
        ArithOp::And,
        Box::new(Expr::compare(CompareOp::Ge, var(11), i64_lit(0))),
        Box::new(Expr::compare(CompareOp::Lt, var(11), i64_lit(12))),
    );
    let guard_param = Expr::compare(CompareOp::Ge, expr::scalar_of("narrow"), i64_lit(1));
    let m1 = facts.push_if_guard(&guard_let, true);
    let m2 = facts.push_if_guard(&guard_assign, true);
    let m3 = facts.push_if_guard(&guard_param, true);

    assert_eq!(facts.range(&var(10)), (Some(1), Some(15)));
    assert_eq!(facts.range(&var(11)), (Some(0), Some(11)));
    assert_eq!(facts.range(&var(12)), (Some(0), Some(7)));
    // `v10 = (i64)narrow` with `0 <= v10 < 16` and `narrow >= 1` tightens `narrow` to `[1, 15]`.
    assert_eq!(facts.range(&expr::scalar_of("narrow")), (Some(1), Some(15)));
    assert_eq!(facts.range(&expr::thread_x()), (Some(0), Some(63)));
    assert_eq!(facts.range(&expr::group_x()), (Some(0), Some(3)));
    assert_eq!(facts.range(&expr::group_size(Axis::X)), (Some(1), Some(64)));
    assert!(facts.proven_in(
        &expr::mul(var(11), i64_lit(1_000_000_000)),
        0,
        i64::MAX as i128
    ));
    assert!(facts.proven_index(&var(12), &i64_lit(8)));
    assert!(facts.proven_nonzero(&expr::scalar_of("narrow")));

    facts.pop_guards(m3);
    facts.pop_guards(m2);
    facts.pop_guards(m1);
}

#[test]
fn inner_counted_loop_invalidates_and_widens_mutated_variables() {
    // 1) A variable initialized before an inner `Stmt::For` and incremented inside it
    //    must lose its pre-loop constant bound.
    // 2) A variable reassigned to an unbounded scalar inside an inner `Stmt::For`
    //    or `Stmt::Loop` must widen and must not accept a stale `push_if_guard`.
    // 3) A range-checked variable reassigned inside an inner loop must lose its check bound.
    let block = vec![
        Stmt::Var {
            var: VarId(10),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(10),
            value: i64_lit(0),
        },
        Stmt::Var {
            var: VarId(11),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(11),
            value: i64_lit(3),
        },
        Stmt::If {
            cond: Expr::Arith(
                ArithOp::Or,
                Box::new(Expr::compare(CompareOp::Lt, var(11), i64_lit(0))),
                Box::new(Expr::compare(CompareOp::Gt, var(11), i64_lit(7))),
            ),
            then_block: vec![fault()],
            else_block: Vec::new(),
        },
        Stmt::For {
            var: VarId(20),
            from: i64_lit(0),
            to: i64_lit(8),
            step: Size::lit(1),
            law: None,
            body: vec![
                Stmt::Assign {
                    var: VarId(10),
                    value: expr::add(var(10), i64_lit(1)),
                },
                Stmt::Assign {
                    var: VarId(11),
                    value: expr::scalar_of("wide"),
                },
            ],
        },
        Stmt::Var {
            var: VarId(12),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Loop {
            body: vec![
                Stmt::Assign {
                    var: VarId(12),
                    value: expr::scalar_of("wide"),
                },
                Stmt::Break,
            ],
        },
    ];

    let mut facts = Facts::analyze(&block, &params(), None);
    let m1 = facts.push_if_guard(&Expr::compare(CompareOp::Lt, var(11), i64_lit(8)), true);
    let m2 = facts.push_if_guard(&Expr::compare(CompareOp::Lt, var(12), i64_lit(8)), true);

    assert_eq!(facts.range(&var(10)), (None, None));
    assert_eq!(facts.bound(&var(10)), None);
    assert_eq!(
        facts.range(&var(11)),
        (Some(i64::MIN as i128), Some(i64::MAX as i128))
    );
    assert!(!facts.proven_in(&var(11), 0, 7));
    assert_eq!(
        facts.range(&var(12)),
        (Some(i64::MIN as i128), Some(i64::MAX as i128))
    );
    assert!(!facts.proven_in(&var(12), i64::MIN as i128, 7));

    facts.pop_guards(m2);
    facts.pop_guards(m1);
}

#[test]
fn top_of_kernel_assumptions_seed_product_equality_and_coordinate_bounds() {
    use crate::program::KernelDomain;
    use crate::types::ElemType;
    use crate::{Kernel, Stage, StageSpan, StageWork};

    let qd_extent = expr::extent_of("b0", 0);
    let h_dim = expr::scalar_of("h_dim");
    let dh = expr::scalar_of("dh");
    let params = vec![
        Param::Buffer {
            name: "b0".to_owned(),
            elem: ElemType::Value(Type::Scalar(ScalarType::F32)),
            access: Access::ReadWrite,
            align: AlignFact::Element,
        },
        Param::extent("b0", 0),
        Param::Scalar {
            name: "h_dim".to_owned(),
            ty: Type::Scalar(ScalarType::I32),
        },
        Param::Scalar {
            name: "dh".to_owned(),
            ty: Type::Scalar(ScalarType::I32),
        },
    ];
    let assumptions = vec![
        Expr::compare(CompareOp::Ge, h_dim.clone(), i64_lit(1)),
        Expr::compare(CompareOp::Le, h_dim.clone(), i64_lit(4096)),
        Expr::compare(CompareOp::Ge, dh.clone(), i64_lit(1)),
        Expr::compare(CompareOp::Le, dh.clone(), i64_lit(960)),
        Expr::compare(
            CompareOp::Eq,
            expr::mul(h_dim.clone(), dh.clone()),
            qd_extent.clone(),
        ),
    ];

    let launch = Launch::linear(Size::lit(64), Size::extent("b0", 0));
    let body = vec![
        Stmt::Let {
            var: VarId(10),
            value: Expr::Arith(ArithOp::Div, Box::new(lane()), Box::new(dh.clone())),
        },
        Stmt::Let {
            var: VarId(11),
            value: Expr::Arith(ArithOp::Rem, Box::new(lane()), Box::new(dh.clone())),
        },
        Stmt::Let {
            var: VarId(12),
            value: expr::add(expr::mul(var(10), dh.clone()), var(11)),
        },
        Stmt::Var {
            var: VarId(13),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(13),
            value: i64_lit(0),
        },
        Stmt::Loop {
            body: vec![
                Stmt::Let {
                    var: VarId(14),
                    value: Expr::compare(CompareOp::Lt, var(13), h_dim.clone()),
                },
                Stmt::If {
                    cond: Expr::Unary(crate::ir::UnaryOp::Not, Box::new(var(14))),
                    then_block: vec![Stmt::Break],
                    else_block: Vec::new(),
                },
                Stmt::Let {
                    var: VarId(15),
                    value: expr::mul(expr::mul(var(13), dh.clone()), i64_lit(1_000_000_000_000)),
                },
                Stmt::Assign {
                    var: VarId(13),
                    value: expr::add(var(13), i64_lit(1)),
                },
            ],
        },
    ];

    let guard = Expr::compare(CompareOp::Lt, lane(), qd_extent.clone());
    let mut facts = Facts::analyze_with_assumptions(&body, &params, Some(&launch), &assumptions);
    assert_eq!(facts.range(&h_dim), (Some(1), Some(4096)));
    assert_eq!(facts.range(&dh), (Some(1), Some(960)));
    assert_eq!(facts.range(&qd_extent), (Some(1), Some(4096 * 960)));

    let mark = facts.push_if_guard(&guard, true);
    assert_eq!(
        facts.range(&var(10)),
        (Some(0), Some(4095)),
        "lane / dh under lane < h_dim * dh must derive [0, 4095]"
    );
    assert!(
        facts.proven_in(&var(10), 0, 4095),
        "the `h ∈ 0 … 4095` ceiling guard must be a proven fact, not a per-lane check"
    );
    assert_eq!(facts.range(&var(11)), (Some(0), Some(959)));
    assert!(
        facts.proven_index(&var(12), &qd_extent),
        "linear product h * dh + rem must prove index < h_dim * dh == b0[0]"
    );
    facts.pop_guards(mark);

    // Without assumptions, `(var(13) * dh) * 1e12` inside the bounded loop requires
    // a wide integer carrier; with `assumptions`, `4095 * 960 * 1e12 < i64::MAX`.
    let make_stage = |stage_assumptions: Vec<Expr>| Stage {
        wide_buffers: Vec::new(),
        work: StageWork::Kernel(Kernel {
            signature: params.clone(),
            domain: KernelDomain::Lane,
            name: "k".to_owned(),
            params: params.clone(),
            shared: Vec::new(),
            private: Vec::new(),
            body: body.clone(),
            assumptions: stage_assumptions,
        }),
        launch: launch.clone(),
        span: StageSpan::default(),
    };
    let unbounded = make_stage(Vec::new());
    let bounded = make_stage(assumptions);
    assert!(
        !crate::carrier::wide_carrier_sites(&unbounded, &[]).is_empty(),
        "without seeded assumptions, wide carrier must still be flagged"
    );
    assert!(
        crate::carrier::wide_carrier_sites(&bounded, &[]).is_empty(),
        "seeded assumptions must eliminate wide-integer-carrier requirement: {:?}",
        crate::carrier::wide_carrier_sites(&bounded, &[])
    );
}

#[test]
fn diamond_let_dag_stays_linear_under_pin_let_and_guards() {
    const DEPTH: u32 = 45;
    let narrow = expr::scalar_of("narrow");
    let mut body = vec![Stmt::Let {
        var: VarId(0),
        value: narrow.clone(),
    }];
    for k in 1..=DEPTH {
        body.push(Stmt::Let {
            var: VarId(k),
            value: expr::add(var(k - 1), var(k - 1)),
        });
    }
    // Second diamond rooted at a counted loop variable (`VarId(100)`).
    let loop_var = VarId(100);
    let mut loop_body = vec![Stmt::Let {
        var: VarId(101),
        value: var(100),
    }];
    for k in 1..=DEPTH {
        loop_body.push(Stmt::Let {
            var: VarId(101 + k),
            value: expr::add(var(100 + k), var(100 + k)),
        });
    }
    body.push(Stmt::For {
        var: loop_var,
        from: i64_lit(0),
        to: i64_lit(4),
        step: Size::lit(1),
        law: None,
        body: loop_body.clone(),
    });

    let mut facts = Facts::analyze(&body, &params(), None);

    // Pin the 45-deep diamond DAG without guards.
    for stmt in &body[..=DEPTH as usize] {
        if let Stmt::Let { var, value } = stmt {
            facts.pin_let(*var, value);
        }
    }
    let full_lo = i128::from(i32::MIN) << DEPTH;
    let full_hi = i128::from(i32::MAX) << DEPTH;
    assert_eq!(facts.range(&var(DEPTH)), (Some(full_lo), Some(full_hi)));
    assert_eq!(
        facts.bound(&var(DEPTH)),
        Some(i32::MIN.unsigned_abs() as u128 * (1_u128 << DEPTH))
    );

    // Push an upstream `if` guard after pinning: must tighten `v45` in O(N) time.
    let cond = Expr::Arith(
        ArithOp::And,
        Box::new(Expr::compare(CompareOp::Ge, narrow.clone(), i64_lit(0))),
        Box::new(Expr::compare(CompareOp::Lt, narrow.clone(), i64_lit(10))),
    );
    let if_mark = facts.push_if_guard(&cond, true);
    assert_eq!(facts.range(&var(DEPTH)), (Some(0), Some(9_i128 << DEPTH)));
    assert_eq!(facts.bound(&var(DEPTH)), Some(9_u128 << DEPTH));
    facts.pop_guards(if_mark);
    // After popping the guard, no stale tightened entry may remain.
    assert_eq!(facts.range(&var(DEPTH)), (Some(full_lo), Some(full_hi)));

    // Flow guard + snapshot/restore over the same diamond DAG.
    let pre_flow = facts.snapshot_flow();
    let flow_cond = Expr::Arith(
        ArithOp::And,
        Box::new(Expr::compare(CompareOp::Ge, narrow.clone(), i64_lit(1))),
        Box::new(Expr::compare(CompareOp::Le, narrow, i64_lit(3))),
    );
    let flow_mark = facts.push_flow_guard(&flow_cond, true);
    assert_eq!(
        facts.range(&var(DEPTH)),
        (Some(1_i128 << DEPTH), Some(3_i128 << DEPTH))
    );
    assert_eq!(facts.bound(&var(DEPTH)), Some(3_u128 << DEPTH));
    facts.pop_guards(flow_mark);
    facts.restore_flow(pre_flow);
    assert_eq!(facts.range(&var(DEPTH)), (Some(full_lo), Some(full_hi)));

    // Counted `for` guard over a second 45-deep diamond DAG.
    let pre_loop = facts.snapshot_flow();
    let loop_mark = facts.push_for_guard(loop_var, &i64_lit(0), &i64_lit(4));
    for stmt in &loop_body {
        if let Stmt::Let { var, value } = stmt {
            facts.pin_let(*var, value);
        }
    }
    assert_eq!(
        facts.range(&var(101 + DEPTH)),
        (Some(0), Some(3_i128 << DEPTH))
    );
    assert_eq!(facts.bound(&var(101 + DEPTH)), Some(3_u128 << DEPTH));
    facts.pop_guards(loop_mark);
    facts.restore_flow(pre_loop);
    assert_eq!(
        facts.range(&var(101 + DEPTH)),
        (Some(0), Some(4_i128 << DEPTH))
    );
}

#[test]
fn upstream_guard_and_flow_invalidation_do_not_serve_stale_cache() {
    // 1) `let y = x + 1` pinned before `if x < 10` must tighten under the guard
    //    and return to its unguarded interval once popped.
    let narrow = expr::scalar_of("narrow");
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: narrow.clone(),
        },
        Stmt::Let {
            var: VarId(1),
            value: expr::add(var(0), i64_lit(1)),
        },
        // 2) Mutable `var m` with a flow guard, pinned `let p = m + 1`, then
        //    reassigned so `invalidate_flow_var(m)` drops the guard on `m`
        //    while keeping `p`'s pinned range.
        Stmt::Var {
            var: VarId(2),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(2),
            value: narrow.clone(),
        },
        Stmt::Let {
            var: VarId(3),
            value: expr::add(var(2), i64_lit(1)),
        },
        Stmt::Assign {
            var: VarId(2),
            value: expr::scalar_of("wide"),
        },
    ];
    let mut facts = Facts::analyze(&body, &params(), None);
    facts.pin_let(VarId(0), &narrow);
    facts.pin_let(VarId(1), &expr::add(var(0), i64_lit(1)));

    let unguarded_y = (
        Some(i128::from(i32::MIN) + 1),
        Some(i128::from(i32::MAX) + 1),
    );
    assert_eq!(facts.range(&var(1)), unguarded_y);

    let mark = facts.push_if_guard(&Expr::compare(CompareOp::Lt, var(0), i64_lit(10)), true);
    assert_eq!(
        facts.range(&var(1)),
        (Some(i128::from(i32::MIN) + 1), Some(10))
    );
    assert_eq!(
        facts.bound(&var(1)),
        Some((i128::from(i32::MIN) + 1).unsigned_abs())
    );
    facts.pop_guards(mark);
    assert_eq!(facts.range(&var(1)), unguarded_y);

    let flow_cond = Expr::Arith(
        ArithOp::And,
        Box::new(Expr::compare(CompareOp::Ge, var(2), i64_lit(0))),
        Box::new(Expr::compare(CompareOp::Lt, var(2), i64_lit(10))),
    );
    let flow_mark = facts.push_flow_guard(&flow_cond, true);
    assert_eq!(facts.range(&var(2)), (Some(0), Some(9)));
    assert_eq!(facts.bound(&var(2)), Some(9));
    facts.pin_let(VarId(3), &expr::add(var(2), i64_lit(1)));
    assert_eq!(facts.range(&var(3)), (Some(1), Some(10)));

    facts.invalidate_flow_var(VarId(2));
    assert_eq!(
        facts.range(&var(2)),
        (Some(i128::from(i64::MIN)), Some(i128::from(i64::MAX)))
    );
    assert_eq!(facts.bound(&var(2)), Some(i64::MIN.unsigned_abs() as u128));
    assert_eq!(facts.range(&var(3)), (Some(1), Some(10)));
    facts.pop_guards(flow_mark);
}

#[test]
fn quotient_product_handles_narrowed_u32_division_and_clamped_negative_shift() {
    let ext0 = Expr::ExtentOf {
        buffer: "b".to_owned(),
        axis: 0,
    };
    let ext1 = Expr::ExtentOf {
        buffer: "b".to_owned(),
        axis: 1,
    };
    let launch = Launch::linear(
        Size::Mul(
            Box::new(Size::extent("b", 0)),
            Box::new(Size::extent("b", 1)),
        ),
        Size::lit(64),
    );
    let params = vec![
        Param::buffer("b", ScalarType::F32, Access::Read),
        Param::Extent {
            buffer: "b".to_owned(),
            axis: 0,
        },
        Param::Extent {
            buffer: "b".to_owned(),
            axis: 1,
        },
    ];
    let limit = expr::mul(
        expr::convert(ext0, ScalarType::U64),
        expr::convert(ext1.clone(), ScalarType::U64),
    );
    let lane_u64 = expr::convert(lane(), ScalarType::U64);
    let lane_u32 = expr::convert(lane_u64.clone(), ScalarType::U32);
    let ext1_i64 = expr::convert(ext1.clone(), ScalarType::I64);
    let narrowed_div = expr::convert(expr::div(lane_u32, ext1), ScalarType::I64);
    let clamped_shift = expr::sub(max_of(i64_lit(2), narrowed_div.clone()), i64_lit(2));

    let body = vec![
        Stmt::If {
            cond: Expr::compare(CompareOp::Ge, lane_u64, limit),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        },
        Stmt::Let {
            var: VarId(0),
            value: expr::mul(narrowed_div, ext1_i64.clone()),
        },
        Stmt::Let {
            var: VarId(1),
            value: expr::mul(clamped_shift, ext1_i64),
        },
    ];
    let mut facts = Facts::analyze(&body, &params, Some(&launch));
    let _mark = facts.push_flow_guard(
        &Expr::compare(
            CompareOp::Lt,
            expr::convert(lane(), ScalarType::U64),
            expr::mul(
                expr::convert(
                    Expr::ExtentOf {
                        buffer: "b".to_owned(),
                        axis: 0,
                    },
                    ScalarType::U64,
                ),
                expr::convert(
                    Expr::ExtentOf {
                        buffer: "b".to_owned(),
                        axis: 1,
                    },
                    ScalarType::U64,
                ),
            ),
        ),
        true,
    );
    let direct = facts.range(&var(0));
    assert!(
        direct.0 == Some(0) && direct.1.is_some_and(|hi| hi <= i128::from(INDEX_LIMIT)),
        "narrowed u32 quotient product should stay within INDEX_LIMIT: {direct:?}"
    );
    let shifted = facts.range(&var(1));
    assert!(
        shifted.0 == Some(0) && shifted.1.is_some_and(|hi| hi <= i128::from(INDEX_LIMIT)),
        "clamped negative-shift quotient product should stay within INDEX_LIMIT: {shifted:?}"
    );
}

#[test]
fn bounded_extent_product_proves_clamped_row_and_shifted_neighbor_indices() {
    let ext0 = expr::convert(
        Expr::ExtentOf {
            buffer: "b".to_owned(),
            axis: 0,
        },
        ScalarType::I64,
    );
    let ext1 = expr::convert(
        Expr::ExtentOf {
            buffer: "b".to_owned(),
            axis: 1,
        },
        ScalarType::I64,
    );
    let params = vec![
        Param::buffer("b", ScalarType::F32, Access::Read),
        Param::Extent {
            buffer: "b".to_owned(),
            axis: 0,
        },
        Param::Extent {
            buffer: "b".to_owned(),
            axis: 1,
        },
    ];
    let nonneg = max_of(i64_lit(0), expr::convert(lane(), ScalarType::I64));
    let clamped_last = min_of(nonneg.clone(), expr::sub(ext0.clone(), i64_lit(1)));
    let clamped_penultimate = min_of(nonneg, expr::sub(ext0, i64_lit(2)));
    let next_row = expr::add(clamped_penultimate, i64_lit(1));

    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: expr::mul(clamped_last, ext1.clone()),
        },
        Stmt::Let {
            var: VarId(1),
            value: expr::mul(next_row, ext1),
        },
    ];
    let mut facts = Facts::analyze(&body, &params, None);
    let last_range = facts.range(&var(0));
    assert_eq!(last_range, (Some(0), Some(i128::from(INDEX_LIMIT) - 1)));
    let next_range = facts.range(&var(1));
    assert_eq!(next_range, (Some(0), Some(i128::from(INDEX_LIMIT) - 1)));
}

#[test]
fn guarded_counter_recognizes_empty_then_and_break_else() {
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(0),
        },
        Stmt::Loop {
            body: vec![
                Stmt::Let {
                    var: VarId(1),
                    value: Expr::compare(CompareOp::Le, var(0), i64_lit(3)),
                },
                Stmt::If {
                    cond: var(1),
                    then_block: Vec::new(),
                    else_block: vec![Stmt::Break],
                },
                Stmt::Let {
                    var: VarId(2),
                    value: expr::add(var(0), i64_lit(8)),
                },
                Stmt::Assign {
                    var: VarId(0),
                    value: expr::add(var(0), i64_lit(1)),
                },
            ],
        },
    ];
    let mut facts = Facts::analyze(&body, &[], None);
    assert_eq!(facts.range(&var(0)), (Some(0), Some(4)));
    assert_eq!(facts.range(&var(2)), (Some(8), Some(12)));
}

#[test]
fn quotient_product_does_not_look_through_lossy_integer_conversion() {
    let narrow_quotient = expr::convert(
        expr::convert(expr::div(i64_lit(255), i64_lit(1)), ScalarType::I8),
        ScalarType::I64,
    );
    let mut facts = Facts::standalone();
    assert!(
        super::quotient_product(&mut facts, &narrow_quotient, &i64_lit(1)).is_none(),
        "quotient_product must not look through a conversion whose target cannot hold the quotient"
    );

    let wide_params = params();
    let empty = Vec::new();
    let mut wide_facts = Facts::analyze(&empty, &wide_params, None);
    let narrow_wide_quotient = expr::convert(
        expr::convert(
            expr::div(Expr::ScalarOf("wide".to_owned()), i64_lit(1)),
            ScalarType::I8,
        ),
        ScalarType::I64,
    );
    assert!(
        super::quotient_product(&mut wide_facts, &narrow_wide_quotient, &i64_lit(1)).is_none(),
        "quotient_product must reject an unguarded i64 -> i8 conversion"
    );
    assert_eq!(
        wide_facts.range(&expr::mul(narrow_wide_quotient, i64_lit(1))),
        (Some(-128), Some(127))
    );
}

#[test]
fn truncating_conversion_guard_does_not_bound_unconverted_extent_product() {
    let ext0 = Expr::ExtentOf {
        buffer: "b".to_owned(),
        axis: 0,
    };
    let ext1 = expr::convert(
        Expr::ExtentOf {
            buffer: "b".to_owned(),
            axis: 1,
        },
        ScalarType::I64,
    );
    let params = vec![
        Param::Scalar {
            name: "wide".to_owned(),
            ty: Type::Scalar(ScalarType::I64),
        },
        Param::buffer("b", ScalarType::F32, Access::Read),
        Param::Extent {
            buffer: "b".to_owned(),
            axis: 0,
        },
        Param::Extent {
            buffer: "b".to_owned(),
            axis: 1,
        },
    ];
    let x = Expr::ScalarOf("wide".to_owned());
    let truncated = expr::convert(expr::convert(x.clone(), ScalarType::U8), ScalarType::U32);
    let empty = Vec::new();
    let mut facts = Facts::analyze(&empty, &params, None);
    let _guard = facts.push_flow_guard(&Expr::compare(CompareOp::Lt, truncated, ext0), true);
    let product = expr::mul(x, ext1);
    let range = facts.range(&product);
    assert!(
        range.1.is_none_or(|hi| hi > i128::from(INDEX_LIMIT)),
        "u32(u8(x)) < extent(b, 0) must not prove x * extent(b, 1) <= INDEX_LIMIT: {range:?}"
    );
}

#[test]
fn quotient_product_does_not_use_reassigned_numerator() {
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(100),
        },
        Stmt::Let {
            var: VarId(1),
            value: expr::div(var(0), i64_lit(1)),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(0),
        },
    ];
    let mut facts = Facts::analyze(&body, &[], None);
    facts.record_flow_assign(VarId(0), &i64_lit(100));
    facts.pin_let(VarId(1), &expr::div(var(0), i64_lit(1)));
    facts.record_flow_assign(VarId(0), &i64_lit(0));
    let product = expr::mul(var(1), i64_lit(1));
    let range = facts.range(&product);
    assert!(
        range.1.is_none_or(|hi| hi >= 100),
        "reassigned numerator must not tighten captured quotient product below 100: {range:?}"
    );
}

#[test]
fn strict_upper_sub_does_not_use_reassigned_subtrahend() {
    let ext0 = expr::convert(
        Expr::ExtentOf {
            buffer: "b".to_owned(),
            axis: 0,
        },
        ScalarType::I64,
    );
    let ext1 = expr::convert(
        Expr::ExtentOf {
            buffer: "b".to_owned(),
            axis: 1,
        },
        ScalarType::I64,
    );
    let params = vec![
        Param::buffer("b", ScalarType::F32, Access::Read),
        Param::Extent {
            buffer: "b".to_owned(),
            axis: 0,
        },
        Param::Extent {
            buffer: "b".to_owned(),
            axis: 1,
        },
    ];
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(0),
        },
        Stmt::Let {
            var: VarId(1),
            value: expr::sub(ext0.clone(), var(0)),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(1),
        },
    ];
    let mut facts = Facts::analyze(&body, &params, None);
    facts.record_flow_assign(VarId(0), &i64_lit(0));
    facts.pin_let(VarId(1), &expr::sub(ext0, var(0)));
    facts.record_flow_assign(VarId(0), &i64_lit(1));
    let product = expr::mul(var(1), ext1);
    let range = facts.range(&product);
    assert!(
        range.1.is_none_or(|hi| hi >= i128::from(INDEX_LIMIT)),
        "reassigned subtrahend must not prove captured difference strictly below extent: {range:?}"
    );
}

#[test]
fn reassigned_var_guard_does_not_bound_stale_alias_extent_product() {
    let ext0 = expr::convert(
        Expr::ExtentOf {
            buffer: "b".to_owned(),
            axis: 0,
        },
        ScalarType::I64,
    );
    let ext1 = expr::convert(
        Expr::ExtentOf {
            buffer: "b".to_owned(),
            axis: 1,
        },
        ScalarType::I64,
    );
    let params = vec![
        Param::Scalar {
            name: "wide".to_owned(),
            ty: Type::Scalar(ScalarType::I64),
        },
        Param::buffer("b", ScalarType::F32, Access::Read),
        Param::Extent {
            buffer: "b".to_owned(),
            axis: 0,
        },
        Param::Extent {
            buffer: "b".to_owned(),
            axis: 1,
        },
    ];
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(0),
            value: Expr::ScalarOf("wide".to_owned()),
        },
        Stmt::Let {
            var: VarId(1),
            value: var(0),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(0),
        },
    ];
    let mut facts = Facts::analyze(&body, &params, None);
    facts.record_flow_assign(VarId(0), &Expr::ScalarOf("wide".to_owned()));
    facts.pin_let(VarId(1), &var(0));
    facts.record_flow_assign(VarId(0), &i64_lit(0));
    let _guard = facts.push_flow_guard(&Expr::compare(CompareOp::Lt, var(0), ext0), true);
    let product = expr::mul(var(1), ext1);
    let range = facts.range(&product);
    assert!(
        range.1.is_none_or(|hi| hi > i128::from(INDEX_LIMIT)),
        "guard on reassigned x must not bound stale alias q * extent(b, 1): {range:?}"
    );
}

#[test]
fn transient_symbolic_and_equality_guards_disable_base_cache() {
    use std::collections::BTreeSet;

    let mut facts = Facts::default();
    let left = var(0);
    let right = var(1);
    assert!(facts.no_transient_guards());
    facts
        .flow
        .push_scoped_symbolic(left.clone(), right.clone(), false);
    assert!(!facts.no_transient_guards());
    facts.flow.scoped.symbolic.clear();
    facts.flow.push_scoped_equality(left.clone(), right.clone());
    assert!(!facts.no_transient_guards());
    facts.flow.scoped.equalities.clear();
    facts
        .flow
        .push_flow_symbolic(left, right, true, BTreeSet::new());
    assert!(!facts.no_transient_guards());
    facts.flow.flow.symbolic.clear();
    assert!(facts.no_transient_guards());
    facts
        .flow
        .pin_let(VarId(2), var(0), (None, None), Vec::new(), false);
    assert!(!facts.no_transient_guards());
    facts.flow.flow.pinned_lets.clear();
    assert!(facts.no_transient_guards());
}

#[test]
fn reassigned_surviving_arm_requires_wide_carrier() {
    use crate::program::KernelDomain;
    use crate::{Kernel, Stage, StageSpan, StageWork};
    for exits_then in [true, false] {
        let cond = Expr::compare(
            if exits_then {
                CompareOp::Ge
            } else {
                CompareOp::Lt
            },
            var(0),
            i64_lit(10),
        );
        let assignment = vec![Stmt::Assign {
            var: VarId(0),
            value: i64_lit(1_000_000_000_000),
        }];
        let (then_block, else_block) = if exits_then {
            (vec![Stmt::Return], assignment)
        } else {
            (assignment, vec![Stmt::Return])
        };
        let body = vec![
            Stmt::Var {
                var: VarId(0),
                ty: Type::Scalar(ScalarType::I64),
            },
            Stmt::If {
                cond,
                then_block,
                else_block,
            },
            Stmt::Let {
                var: VarId(1),
                value: expr::mul(var(0), i64_lit(1_000_000_000_000)),
            },
        ];
        let stage = Stage {
            wide_buffers: Vec::new(),
            work: StageWork::Kernel(Kernel {
                signature: vec![],
                domain: KernelDomain::Lane,
                name: "k".to_owned(),
                params: vec![],
                shared: vec![],
                private: vec![],
                body,
                assumptions: vec![],
            }),
            launch: Launch::linear(Size::lit(64), Size::lit(1)),
            span: StageSpan::default(),
        };
        assert!(!crate::carrier::wide_carrier_sites(&stage, &[]).is_empty());
    }
}

#[test]
fn carrier_joins_assigned_branch_intervals() {
    use crate::program::KernelDomain;
    use crate::{Kernel, Stage, StageSpan, StageWork};
    let sites = |then_value: Expr, else_block: Block| {
        let body = vec![
            Stmt::Var {
                var: VarId(0),
                ty: Type::Scalar(ScalarType::I64),
            },
            Stmt::If {
                cond: Expr::compare(CompareOp::Lt, expr::scalar_of("condition"), i64_lit(10)),
                then_block: vec![Stmt::Assign {
                    var: VarId(0),
                    value: then_value,
                }],
                else_block,
            },
            Stmt::Let {
                var: VarId(1),
                value: expr::add(var(0), i64_lit(1)),
            },
        ];
        let stage = Stage {
            wide_buffers: Vec::new(),
            work: StageWork::Kernel(Kernel {
                signature: vec![],
                domain: KernelDomain::Lane,
                name: "k".to_owned(),
                params: vec![],
                shared: vec![],
                private: vec![],
                body,
                assumptions: vec![],
            }),
            launch: Launch::linear(Size::lit(64), Size::lit(1)),
            span: StageSpan::default(),
        };
        crate::carrier::wide_carrier_sites(&stage, &[])
    };
    let assign = |value| {
        vec![Stmt::Assign {
            var: VarId(0),
            value,
        }]
    };
    assert!(sites(i64_lit(2), assign(i64_lit(5))).is_empty());
    assert!(sites(i64_lit(2), vec![Stmt::Return]).is_empty());
    assert_eq!(
        sites(i64_lit(2), assign(expr::scalar_of("unknown"))),
        vec!["i64 add"]
    );
    assert_eq!(
        sites(i64_lit(2), assign(i64_lit(i64::MAX.into()))),
        vec!["i64 add"]
    );
}

#[test]
fn carrier_join_preserves_subtraction_underflow_checks() {
    use crate::program::KernelDomain;
    use crate::{Kernel, Stage, StageSpan, StageWork};

    let sites = |other: Expr| {
        let stage = Stage {
            wide_buffers: Vec::new(),
            work: StageWork::Kernel(Kernel {
                signature: vec![],
                domain: KernelDomain::Lane,
                name: "k".to_owned(),
                params: vec![],
                shared: vec![],
                private: vec![],
                body: vec![
                    Stmt::Var {
                        var: VarId(0),
                        ty: Type::Scalar(ScalarType::I64),
                    },
                    Stmt::If {
                        cond: Expr::compare(
                            CompareOp::Lt,
                            expr::scalar_of("condition"),
                            i64_lit(10),
                        ),
                        then_block: vec![Stmt::Assign {
                            var: VarId(0),
                            value: i64_lit(0),
                        }],
                        else_block: vec![Stmt::Assign {
                            var: VarId(0),
                            value: other,
                        }],
                    },
                    Stmt::Let {
                        var: VarId(1),
                        value: Expr::Arith(ArithOp::Sub, Box::new(var(0)), Box::new(i64_lit(1))),
                    },
                ],
                assumptions: vec![],
            }),
            launch: Launch::linear(Size::lit(64), Size::lit(1)),
            span: StageSpan::default(),
        };
        crate::carrier::wide_carrier_sites(&stage, &[])
    };
    assert!(sites(i64_lit(10)).is_empty());
    assert_eq!(sites(i64_lit(i64::MIN.into())), vec!["i64 sub"]);
    assert_eq!(sites(expr::scalar_of("unknown")), vec!["i64 sub"]);
}

#[test]
fn carrier_does_not_use_later_branch_assignments_at_entry() {
    use crate::program::KernelDomain;
    use crate::{Kernel, Stage, StageSpan, StageWork};
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(0),
            value: expr::scalar_of("unknown"),
        },
        Stmt::Let {
            var: VarId(1),
            value: expr::add(var(0), i64_lit(1)),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Lt, expr::scalar_of("condition"), i64_lit(10)),
            then_block: vec![Stmt::Assign {
                var: VarId(0),
                value: i64_lit(2),
            }],
            else_block: vec![Stmt::Assign {
                var: VarId(0),
                value: i64_lit(3),
            }],
        },
    ];
    let stage = Stage {
        wide_buffers: Vec::new(),
        work: StageWork::Kernel(Kernel {
            signature: vec![],
            domain: KernelDomain::Lane,
            name: "k".to_owned(),
            params: vec![],
            shared: vec![],
            private: vec![],
            body,
            assumptions: vec![],
        }),
        launch: Launch::linear(Size::lit(64), Size::lit(1)),
        span: StageSpan::default(),
    };
    assert_eq!(
        crate::carrier::wide_carrier_sites(&stage, &[]),
        vec!["i64 add"]
    );
}

#[test]
fn a_narrow_counter_increment_needs_no_wide_carrier() {
    use crate::program::KernelDomain;
    use crate::{Kernel, Stage, StageSpan, StageWork};
    let sites = |counter: Type, value: &str| {
        let body = vec![
            Stmt::Var {
                var: VarId(0),
                ty: counter,
            },
            Stmt::If {
                cond: Expr::compare(CompareOp::Lt, var(0), i64_lit(10)),
                then_block: vec![Stmt::Assign {
                    var: VarId(0),
                    value: expr::scalar_of(value),
                }],
                else_block: vec![Stmt::Assign {
                    var: VarId(0),
                    value: expr::scalar_of(value),
                }],
            },
            Stmt::Let {
                var: VarId(2),
                value: Expr::Arith(ArithOp::Add, Box::new(var(0)), Box::new(i64_lit(1))),
            },
        ];
        let stage = Stage {
            wide_buffers: Vec::new(),
            work: StageWork::Kernel(Kernel {
                signature: vec![],
                domain: KernelDomain::Lane,
                name: "k".to_owned(),
                params: vec![],
                shared: vec![],
                private: vec![],
                body,
                assumptions: vec![],
            }),
            launch: Launch::linear(Size::lit(64), Size::lit(1)),
            span: StageSpan::default(),
        };
        crate::carrier::wide_carrier_sites(&stage, &[])
    };
    // The merge after the `if` loses the counter's interval, but an `i32`
    // counter plus one cannot leave the signed word whatever its value.
    assert!(sites(Type::Scalar(ScalarType::I32), "narrow").is_empty());
    // An `i64` counter plus one can, so the site stands.
    assert_eq!(
        sites(Type::Scalar(ScalarType::I64), "wide"),
        vec!["i64 add"]
    );
}

#[test]
fn flow_guard_does_not_recover_invalidated_let_expression() {
    let condition = Expr::compare(CompareOp::Lt, var(0), i64_lit(0));
    let body = vec![
        Stmt::Assign {
            var: VarId(0),
            value: expr::scalar_of("narrow"),
        },
        Stmt::Let {
            var: VarId(1),
            value: condition.clone(),
        },
        Stmt::Assign {
            var: VarId(0),
            value: expr::scalar_of("narrow"),
        },
    ];
    let mut facts = Facts::analyze(&body, &params(), None);
    facts.pin_let(VarId(1), &condition);
    facts.invalidate_flow_var(VarId(0));
    let mark = facts.push_flow_guard(&var(1), true);
    assert_eq!(
        facts.range(&var(0)),
        (Some(i32::MIN.into()), Some(i32::MAX.into()))
    );
    facts.pop_guards(mark);
}

#[test]
fn flow_guard_does_not_expand_ambiguous_let_definition() {
    let body = vec![
        Stmt::Let {
            var: VarId(1),
            value: Expr::compare(CompareOp::Lt, var(0), i64_lit(0)),
        },
        Stmt::Let {
            var: VarId(1),
            value: Expr::compare(CompareOp::Gt, var(0), i64_lit(0)),
        },
        Stmt::Assign {
            var: VarId(0),
            value: expr::scalar_of("narrow"),
        },
    ];
    let mut facts = Facts::analyze(&body, &params(), None);
    let mark = facts.push_flow_guard(&var(1), true);
    assert_eq!(
        facts.range(&var(0)),
        (Some(i32::MIN.into()), Some(i32::MAX.into()))
    );
    facts.pop_guards(mark);
}

#[test]
fn flow_guard_fallback_requires_immutable_predicate() {
    let condition = Expr::compare(CompareOp::Lt, var(0), i64_lit(10));
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: ScalarType::I64.into(),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(1),
        },
        Stmt::Let {
            var: VarId(1),
            value: condition.clone(),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(100),
        },
    ];
    let mut facts = Facts::analyze(&body, &params(), None);
    // Without a pin, the fallback must not infer facts about the reassigned x.
    facts.push_flow_guard(&var(1), true);
    assert!(facts.flow.flow.guards.is_empty());
    assert!(facts.flow.flow.symbolic.is_empty());
    facts.pin_let(VarId(1), &condition);
    facts.invalidate_flow_var(VarId(0));
    facts.push_flow_guard(&var(1), true);
    assert!(facts.flow.flow.guards.is_empty());
    assert!(facts.flow.flow.symbolic.is_empty());
}

#[test]
fn record_flow_assign_does_not_revive_invalidated_let_predicate() {
    // Driver-order repro: `Var x; Assign x; Let b = x < 10; pin_let(b);
    // Assign x = 100` goes through `record_flow_assign`, which invalidates the
    // pinned predicate. `if b` must not resurrect it as a bound on x.
    let condition = Expr::compare(CompareOp::Lt, var(0), i64_lit(10));
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: ScalarType::I64.into(),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(1),
        },
        Stmt::Let {
            var: VarId(1),
            value: condition.clone(),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(100),
        },
    ];
    let mut facts = Facts::analyze(&body, &params(), None);
    facts.pin_let(VarId(1), &condition);
    facts.record_flow_assign(VarId(0), &i64_lit(100));
    facts.push_flow_guard(&var(1), true);
    // Only the assignment's own bound on x survives; the stale `x < 10` does not.
    assert_eq!(facts.range(&var(0)), (Some(100), Some(100)));
    assert_eq!(facts.flow.flow.guards.len(), 1);
    assert!(facts.flow.flow.symbolic.is_empty());
}

#[test]
fn flow_guard_fallback_accepts_single_immutable_predicate() {
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: expr::scalar_of("narrow"),
        },
        Stmt::Let {
            var: VarId(1),
            value: Expr::compare(CompareOp::Lt, var(0), i64_lit(10)),
        },
    ];
    let mut facts = Facts::analyze(&body, &params(), None);
    facts.push_flow_guard(&var(1), true);
    assert_eq!(facts.range(&var(0)).1, Some(9));
    assert!(!facts.flow.flow.guards.is_empty());
    assert!(!facts.flow.flow.symbolic.is_empty());
}

#[test]
fn transient_symbolic_quotient_does_not_escape_loop() {
    let bit_or = |e| Expr::Arith(ArithOp::BitOr, Box::new(e), Box::new(i64_lit(0)));
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: max_of(bit_or(expr::scalar_of("wide")), i64_lit(0)),
        },
        Stmt::Let {
            var: VarId(1),
            value: i64_lit(4),
        },
        Stmt::Let {
            var: VarId(2),
            value: max_of(bit_or(expr::scalar_of("narrow")), i64_lit(1)),
        },
        Stmt::Let {
            var: VarId(3),
            value: expr::div(var(0), var(2)),
        },
    ];
    let mut facts = Facts::analyze(&body, &params(), None);
    let mark = facts.push_for_guard(
        VarId(0),
        &bit_or(expr::scalar_of("wide")),
        &expr::mul(var(1), var(2)),
    );
    assert!(facts.flow.scoped.guards.is_empty());
    assert_eq!(facts.range(&var(3)), (Some(0), Some(3)));
    assert!(facts.flow.cache.ranges.contains_key(&VarId(3)));
    assert!(!facts.base_cache.ranges.entries.contains_key(&VarId(3)));
    let _ = facts.bound(&var(3));
    assert!(!facts.base_cache.bounds.entries.contains_key(&VarId(3)));
    facts.pop_guards(mark);
    assert!(!facts.flow.cache.ranges.contains_key(&VarId(3)));
    assert_ne!(facts.range(&var(3)), (Some(0), Some(3)));
}

#[test]
fn transient_symbolic_quotient_does_not_escape_branch() {
    let bit_or = |e| Expr::Arith(ArithOp::BitOr, Box::new(e), Box::new(i64_lit(0)));
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: max_of(bit_or(expr::scalar_of("wide")), i64_lit(0)),
        },
        Stmt::Let {
            var: VarId(1),
            value: i64_lit(4),
        },
        Stmt::Let {
            var: VarId(2),
            value: max_of(bit_or(expr::scalar_of("narrow")), i64_lit(1)),
        },
        Stmt::Let {
            var: VarId(3),
            value: expr::div(var(0), var(2)),
        },
    ];
    for flow in [false, true] {
        let mut facts = Facts::analyze(&body, &params(), None);
        let cond = Expr::compare(CompareOp::Lt, var(0), expr::mul(var(1), var(2)));
        let mark = if flow {
            facts.push_flow_guard(&cond, true)
        } else {
            facts.push_if_guard(&cond, true)
        };
        assert_eq!(facts.range(&var(3)), (Some(0), Some(3)));
        assert!(facts.flow.cache.ranges.contains_key(&VarId(3)));
        assert!(!facts.base_cache.ranges.entries.contains_key(&VarId(3)));
        facts.pop_guards(mark);
        assert!(!facts.flow.cache.ranges.contains_key(&VarId(3)));
        assert_ne!(facts.range(&var(3)), (Some(0), Some(3)));
    }
}

#[test]
fn unbounded_narrowed_numerator_does_not_inherit_symbolic_bound() {
    let bit_or = |e| Expr::Arith(ArithOp::BitOr, Box::new(e), Box::new(i64_lit(0)));
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: bit_or(expr::scalar_of("wide")),
        },
        Stmt::Let {
            var: VarId(1),
            value: i64_lit(4),
        },
        Stmt::Let {
            var: VarId(2),
            value: max_of(bit_or(expr::scalar_of("narrow")), i64_lit(1)),
        },
        Stmt::Let {
            var: VarId(3),
            value: expr::div(expr::convert(var(0), ScalarType::U32), var(2)),
        },
    ];
    for flow in [false, true] {
        let mut facts = Facts::analyze(&body, &params(), None);
        let cond = Expr::compare(CompareOp::Lt, var(0), expr::mul(var(1), var(2)));
        let mark = if flow {
            facts.push_flow_guard(&cond, true)
        } else {
            facts.push_if_guard(&cond, true)
        };
        assert!(facts.flow.scoped.guards.is_empty());
        assert!(facts.flow.flow.guards.is_empty());
        // The unbounded source need not survive the narrowing conversion unchanged.
        assert_ne!(facts.range(&var(3)), (Some(0), Some(3)));
        assert!(!facts.base_cache.ranges.entries.contains_key(&VarId(3)));
        facts.pop_guards(mark);
        assert_ne!(facts.range(&var(3)), (Some(0), Some(3)));
    }
}

#[test]
fn flow_guard_fallback_rejects_ambiguous_definition() {
    // Two immutable definitions of the same `let` variable: picking either one
    // would state a bound the variable does not hold, so the fallback states
    // nothing at all.
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: expr::scalar_of("narrow"),
        },
        Stmt::Let {
            var: VarId(1),
            value: Expr::compare(CompareOp::Lt, var(0), i64_lit(10)),
        },
        Stmt::Let {
            var: VarId(1),
            value: Expr::compare(CompareOp::Lt, var(0), i64_lit(20)),
        },
    ];
    let mut facts = Facts::analyze(&body, &params(), None);
    facts.push_flow_guard(&var(1), true);
    assert!(facts.flow.flow.guards.is_empty());
    assert!(facts.flow.flow.symbolic.is_empty());
    assert_eq!(
        facts.range(&var(0)),
        (Some(i32::MIN.into()), Some(i32::MAX.into()))
    );
}

#[test]
fn aliased_product_range_queries_have_bounded_work() {
    use std::collections::BTreeSet;

    let mut facts = Facts::standalone();
    let extent = Expr::ExtentOf {
        buffer: "b".into(),
        axis: 0,
    };
    facts.defs.set_test_let_def(VarId(0), extent.clone());
    for id in 1..=40 {
        facts
            .defs
            .set_test_let_def(VarId(id), expr::mul(var(id - 1), var(id - 1)));
    }
    // The expanded immutable expression has 2^40 leaves; shared aliases
    // must not change the quotient deduction.
    facts
        .defs
        .set_test_let_def(VarId(41), expr::div(var(40), i64_lit(2)));
    assert_eq!(
        super::quotient_product(&mut facts, &var(41), &i64_lit(2)),
        Some((var(40), i64_lit(2)))
    );
    assert!(super::extent_factors(&facts, &var(40), &mut BTreeSet::new()).is_none());
    // The caller that hung reached the walk from `arith_range` on a `Mul` of
    // the aliased quotient; it must finish too. The 40 squarings overflow the
    // interval width, so the product has no bound to report.
    assert_eq!(facts.range(&expr::mul(var(41), i64_lit(2))), (None, None));
    assert_eq!(facts.range(&expr::mul(var(40), i64_lit(1))), (None, None));

    // A normal disjoint product still proves the same extent fact; duplicate
    // axes and cycles must not be mistaken for a valid extent product.
    let other = Expr::ExtentOf {
        buffer: "b".into(),
        axis: 1,
    };
    assert!(super::extent_product(&facts, &var(0), &other));
    assert!(!super::extent_product(&facts, &var(0), &extent));
    facts.defs.set_test_value_def(VarId(42), var(42));
    assert!(super::extent_factors(&facts, &var(42), &mut BTreeSet::new()).is_none());
}

#[test]
fn guarded_counter_survives_non_writing_range_check_if() {
    let fault = Stmt::Fault(crate::ir::FaultRecord {
        code: crate::ir::FAULT_FATAL_ARITHMETIC,
        detail: None,
    });
    let next_check = |v: VarId| Stmt::If {
        cond: Expr::arith(
            ArithOp::Or,
            Expr::compare(CompareOp::Lt, Expr::Var(v), i64_lit(i32::MIN.into())),
            Expr::compare(CompareOp::Gt, Expr::Var(v), i64_lit(i32::MAX.into())),
        ),
        then_block: vec![fault.clone()],
        else_block: vec![],
    };
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(0),
        },
        Stmt::Loop {
            body: vec![
                Stmt::Let {
                    var: VarId(1),
                    value: Expr::compare(CompareOp::Lt, var(0), i64_lit(2560)),
                },
                Stmt::If {
                    cond: var(1),
                    then_block: vec![
                        Stmt::Let {
                            var: VarId(2),
                            value: expr::add(var(0), i64_lit(1)),
                        },
                        Stmt::Let {
                            var: VarId(3),
                            value: var(2),
                        },
                        next_check(VarId(3)),
                        Stmt::Assign {
                            var: VarId(0),
                            value: var(3),
                        },
                    ],
                    else_block: vec![Stmt::Break],
                },
            ],
        },
    ];
    let mut facts = Facts::analyze_without_checks(&body, &[], None);
    assert_eq!(facts.range(&var(0)), (Some(0), Some(2561)));

    // Negative: if an intervening branch overwrites the increment alias, the
    // counter step is no longer proven.
    let clobbered = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(3),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(0),
            value: i64_lit(0),
        },
        Stmt::Loop {
            body: vec![Stmt::If {
                cond: Expr::compare(CompareOp::Lt, var(0), i64_lit(2560)),
                then_block: vec![
                    Stmt::Assign {
                        var: VarId(3),
                        value: expr::add(var(0), i64_lit(1)),
                    },
                    Stmt::If {
                        cond: Expr::compare(CompareOp::Eq, var(0), i64_lit(5)),
                        then_block: vec![Stmt::Assign {
                            var: VarId(3),
                            value: i64_lit(100_000),
                        }],
                        else_block: vec![],
                    },
                    Stmt::Assign {
                        var: VarId(0),
                        value: var(3),
                    },
                ],
                else_block: vec![Stmt::Break],
            }],
        },
    ];
    let mut clobbered_facts = Facts::analyze_without_checks(&clobbered, &[], None);
    assert_eq!(clobbered_facts.range(&var(0)), (None, None));
}

#[test]
fn literal_arithmetic_preserves_overflow_faults_and_carriers() {
    use crate::program::KernelDomain;
    use crate::{Kernel, Stage, StageSpan, StageWork};

    let check = |op, left: Expr, right: Expr, wide: bool| {
        let kernel = Kernel {
            signature: vec![],
            domain: KernelDomain::Lane,
            name: "k".to_owned(),
            params: vec![crate::Param::Scalar {
                name: "x".into(),
                ty: ScalarType::I64.into(),
            }],
            shared: vec![],
            private: vec![],
            body: vec![Stmt::Let {
                var: VarId(0),
                value: Expr::arith(op, left, right),
            }],
            assumptions: vec![],
        };
        assert_eq!(kernel.faults(), wide);
        let stage = Stage {
            wide_buffers: Vec::new(),
            work: StageWork::Kernel(kernel),
            launch: Launch::linear(Size::lit(64), Size::lit(1)),
            span: StageSpan::default(),
        };
        assert_eq!(
            !crate::carrier::wide_carrier_sites(&stage, &[]).is_empty(),
            wide
        );
    };
    let x = || expr::scalar_of("x");
    check(ArithOp::Sub, i64_lit(0), x(), true);
    check(ArithOp::Sub, x(), i64_lit(0), false);
    check(ArithOp::Mul, x(), i64_lit(-1), true);
    check(ArithOp::Mul, i64_lit(-1), x(), true);
    check(ArithOp::Mul, x(), i64_lit(0), false);
}

#[test]
fn right_shift_preserves_signed_interval_and_rejects_unknown_counts() {
    let shift = |value, count| Expr::Arith(ArithOp::Shr, Box::new(value), Box::new(count));
    let mut facts = Facts::standalone();
    assert_eq!(
        facts.range(&shift(i64_lit(-129), i64_lit(7))),
        (Some(-2), Some(-2))
    );
    assert_eq!(
        facts.range(&shift(i64_lit(-129), i64_lit(1000))),
        (Some(-1), Some(-1))
    );
    assert_eq!(
        facts.range(&shift(i64_lit(129), i64_lit(1000))),
        (Some(0), Some(0))
    );
    assert_eq!(facts.range(&shift(i64_lit(129), i64_lit(-1))), (None, None));
    assert_eq!(facts.range(&shift(i64_lit(129), var(0))), (None, None));
    let mut facts = Facts::analyze(&vec![], &params(), None);
    assert_eq!(
        facts.range(&shift(expr::scalar_of("wide"), i64_lit(16))),
        (
            Some(i128::from(i64::MIN) >> 16),
            Some(i128::from(i64::MAX) >> 16)
        )
    );
    assert_eq!(
        facts.range(&shift(expr::scalar_of("wide"), i64_lit(0))),
        (Some(i128::from(i64::MIN)), Some(i128::from(i64::MAX)))
    );
}

#[test]
fn a_packed_load_interval_follows_its_access_width() {
    let packed = |width| expr::packed_load(expr::buffer_at("qs", i64_lit(0)), width);
    let cases = [
        (AccessWidth::W1, 0, i128::from(u8::MAX)),
        (AccessWidth::W2, 0, i128::from(u16::MAX)),
        (AccessWidth::W4, 0, i128::from(u32::MAX)),
    ];
    let mut facts = Facts::standalone();
    for (width, low, high) in cases {
        assert_eq!(facts.range(&packed(width)), (Some(low), Some(high)));
        assert_eq!(facts.bound(&packed(width)), Some(high.unsigned_abs()));
    }
}

#[test]
fn a_single_byte_packed_load_proves_its_widening_and_quotient_index() {
    let byte = || expr::packed_load(expr::buffer_at("qs", i64_lit(0)), AccessWidth::W1);
    let mut facts = Facts::standalone();
    let wide = expr::convert(byte(), ScalarType::I32);
    assert_eq!(facts.range(&wide), (Some(0), Some(i128::from(u8::MAX))));
    assert!(facts.proven_in(&wide, i128::from(i32::MIN), i128::from(i32::MAX)));
    let quotient = expr::div(wide, i64_lit(16));
    assert_eq!(facts.range(&quotient), (Some(0), Some(15)));
    assert!(facts.proven_index(&quotient, &i64_lit(16)));
}

#[test]
fn exhausted_recursive_refinement_widens_and_resets_for_next_query() {
    // Each guard queries the preceding select again while refining its arm.
    // Repeated guard refinement grows much faster than the expression itself.
    let mut value = expr::scalar_of("narrow");
    for _ in 0..8 {
        value = Expr::Select {
            cond: Box::new(Expr::compare(CompareOp::Lt, value.clone(), i64_lit(10))),
            then: Box::new(value),
            otherwise: Box::new(i64_lit(-3)),
        };
    }
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    let interval = facts.range(&value);
    assert_eq!(
        facts.range_work, 512,
        "the refinement budget was not exhausted"
    );
    for result in [i128::from(i32::MIN), -3, 0, 9] {
        assert!(interval.0.is_none_or(|low| low <= result), "{interval:?}");
        assert!(interval.1.is_none_or(|high| high >= result), "{interval:?}");
    }
    assert!(
        interval.0.is_none() || interval.1.is_none(),
        "exhaustion should widen: {interval:?}"
    );
    assert_eq!(
        facts.guard_interval(&expr::scalar_of("narrow")),
        (None, None),
        "branch guards must be restored"
    );
    assert_eq!(facts.range(&i64_lit(7)), (Some(7), Some(7)));
}

#[test]
fn let_aliased_clamp_avoids_guard_churn_and_respects_invalidation() {
    let raw = VarId(1);
    let cmp_lo = VarId(2);
    let alias_lo = VarId(3);
    let mid = VarId(4);
    let cmp_hi = VarId(5);
    let alias_hi = VarId(6);
    let clamped = VarId(7);
    let stale_cmp = VarId(8);
    let stale_alias = VarId(9);

    let lo_select = Expr::Select {
        cond: Box::new(Expr::Var(alias_lo)),
        then: Box::new(i64_lit(0)),
        otherwise: Box::new(Expr::Var(raw)),
    };
    let hi_select = Expr::Select {
        cond: Box::new(Expr::Var(alias_hi)),
        then: Box::new(i64_lit(63)),
        otherwise: Box::new(Expr::Var(mid)),
    };
    let stale_select = Expr::Select {
        cond: Box::new(Expr::Var(stale_alias)),
        then: Box::new(i64_lit(63)),
        otherwise: Box::new(Expr::Var(raw)),
    };
    let body = vec![
        Stmt::Var {
            var: raw,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: mid,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: clamped,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: raw,
            value: expr::scalar_of("narrow"),
        },
        Stmt::Let {
            var: cmp_lo,
            value: Expr::compare(CompareOp::Lt, Expr::Var(raw), i64_lit(0)),
        },
        Stmt::Let {
            var: alias_lo,
            value: Expr::Var(cmp_lo),
        },
        Stmt::Assign {
            var: mid,
            value: lo_select.clone(),
        },
        Stmt::Let {
            var: cmp_hi,
            value: Expr::compare(CompareOp::Gt, Expr::Var(mid), i64_lit(63)),
        },
        Stmt::Let {
            var: alias_hi,
            value: Expr::Var(cmp_hi),
        },
        Stmt::Assign {
            var: clamped,
            value: hi_select.clone(),
        },
        Stmt::Let {
            var: stale_cmp,
            value: Expr::compare(CompareOp::Gt, Expr::Var(raw), i64_lit(63)),
        },
        Stmt::Let {
            var: stale_alias,
            value: Expr::Var(stale_cmp),
        },
        Stmt::Assign {
            var: raw,
            value: expr::scalar_of("unbounded"),
        },
    ];
    let mut facts = Facts::analyze(&body, &params(), None);
    facts.record_flow_assign(raw, &expr::scalar_of("narrow"));
    facts.pin_let(
        cmp_lo,
        &Expr::compare(CompareOp::Lt, Expr::Var(raw), i64_lit(0)),
    );
    facts.pin_let(alias_lo, &Expr::Var(cmp_lo));
    facts.record_flow_assign(mid, &lo_select);
    facts.pin_let(
        cmp_hi,
        &Expr::compare(CompareOp::Gt, Expr::Var(mid), i64_lit(63)),
    );
    facts.pin_let(alias_hi, &Expr::Var(cmp_hi));
    facts.record_flow_assign(clamped, &hi_select);

    assert_eq!(facts.range(&Expr::Var(clamped)), (Some(0), Some(63)));
    assert!(
        facts.range_work < 32,
        "let-aliased clamp should stay cheap, got {}",
        facts.range_work
    );

    // Reassigning `raw` must invalidate `stale_cmp` so `stale_select` is not treated as a clamp.
    facts.pin_let(
        stale_cmp,
        &Expr::compare(CompareOp::Gt, Expr::Var(raw), i64_lit(63)),
    );
    facts.pin_let(stale_alias, &Expr::Var(stale_cmp));
    facts.record_flow_assign(raw, &expr::scalar_of("unbounded"));
    assert_eq!(facts.range(&stale_select), (None, None));
}

#[test]
fn exhausted_query_preserves_flow_guard_without_poisoning_cache() {
    let guarded = VarId(1);
    let body = vec![
        Stmt::Var {
            var: guarded,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: guarded,
            value: expr::scalar_of("narrow"),
        },
    ];
    let mut facts = Facts::analyze(&body, &params(), None);
    facts.record_flow_assign(guarded, &i64_lit(42));
    facts.range_depth = 1;
    facts.range_work = 512;
    assert_eq!(facts.range(&Expr::Var(guarded)), (Some(42), Some(42)));
    facts.range_depth = 0;
    assert_eq!(facts.range(&Expr::Var(guarded)), (Some(42), Some(42)));
}

#[test]
fn flow_guard_on_constant_multiple_tightens_factor_and_aligned_product() {
    let params = vec![
        Param::Scalar {
            name: "lane_u32".into(),
            ty: Type::Scalar(ScalarType::U32),
        },
        Param::Scalar {
            name: "unbounded_i64".into(),
            ty: Type::Scalar(ScalarType::I64),
        },
    ];
    let factor = expr::convert(
        Expr::arith(ArithOp::Shr, expr::scalar_of("lane_u32"), expr::lit_u32(5)),
        ScalarType::I64,
    );
    let product = Expr::arith(ArithOp::Mul, factor.clone(), i64_lit(4096));
    let mut facts = Facts::analyze(&Vec::new(), &params, None);
    let guard = Expr::compare(CompareOp::Gt, product.clone(), i64_lit(i32::MAX.into()));
    let mark = facts.push_flow_guard(&guard, false);
    assert_eq!(facts.range(&factor), (Some(0), Some(524_287)));
    assert_eq!(facts.range(&product), (Some(0), Some(2_147_479_552)));
    assert!(facts.proven_in(
        &Expr::arith(ArithOp::Add, product.clone(), i64_lit(4095)),
        i32::MIN.into(),
        i32::MAX.into(),
    ));
    facts.pop_guards(mark);

    // Negative: an unbounded factor whose product could overflow i64 must not
    // be tightened via exact division.
    let wide_factor = expr::scalar_of("unbounded_i64");
    let wide_product = Expr::arith(ArithOp::Mul, wide_factor.clone(), i64_lit(4096));
    let wide_guard = Expr::compare(
        CompareOp::Gt,
        wide_product.clone(),
        i64_lit(i32::MAX.into()),
    );
    let wide_mark = facts.push_flow_guard(&wide_guard, false);
    assert_eq!(
        facts.range(&wide_factor),
        (Some(i64::MIN.into()), Some(i64::MAX.into()))
    );
    assert_eq!(
        facts.range(&wide_product),
        (Some(i128::from(i64::MIN) * 4096), Some(i32::MAX.into()))
    );
    facts.pop_guards(wide_mark);

    // Reassigning a mutable factor `m` after guarding `let p = m * 2` must
    // invalidate the derived guard on `m`.
    let m = VarId(10);
    let p = VarId(11);
    let init_m = expr::convert(expr::scalar_of("lane_u32"), ScalarType::I64);
    let p_expr = Expr::arith(ArithOp::Mul, Expr::Var(m), i64_lit(2));
    let mut_body = vec![
        Stmt::Var {
            var: m,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: m,
            value: init_m.clone(),
        },
        Stmt::Let {
            var: p,
            value: p_expr.clone(),
        },
        Stmt::Assign {
            var: m,
            value: expr::scalar_of("unbounded_i64"),
        },
    ];
    let mut mut_facts = Facts::analyze(&mut_body, &params, None);
    mut_facts.record_flow_assign(m, &init_m);
    mut_facts.pin_let(p, &p_expr);
    let p_guard = Expr::compare(CompareOp::Gt, Expr::Var(p), i64_lit(101));
    let p_mark = mut_facts.push_flow_guard(&p_guard, false);
    assert_eq!(mut_facts.range(&Expr::Var(m)), (Some(0), Some(50)));
    assert_eq!(mut_facts.range(&Expr::Var(p)), (Some(0), Some(100)));
    mut_facts.invalidate_flow_var(m);
    assert_eq!(
        mut_facts.range(&Expr::Var(m)),
        (Some(i64::MIN.into()), Some(i64::MAX.into()))
    );
    mut_facts.pop_guards(p_mark);
}

#[test]
fn product_flow_guard_follows_single_assign_copy_chain() {
    let params = vec![Param::Scalar {
        name: "lane_u32".into(),
        ty: Type::Scalar(ScalarType::U32),
    }];
    let v0 = VarId(1);
    let v1 = VarId(2);
    let v2 = VarId(3);
    let factor = expr::convert(expr::scalar_of("lane_u32"), ScalarType::I64);
    let mul = Expr::arith(ArithOp::Mul, factor.clone(), i64_lit(4096));
    let body = vec![
        Stmt::Let {
            var: v0,
            value: mul.clone(),
        },
        Stmt::Let {
            var: v1,
            value: Expr::Var(v0),
        },
        Stmt::Let {
            var: v2,
            value: Expr::Var(v1),
        },
    ];
    let mut facts = Facts::analyze(&body, &params, None);
    facts.pin_let(v0, &mul);
    facts.pin_let(v1, &Expr::Var(v0));
    facts.pin_let(v2, &Expr::Var(v1));
    let guard = Expr::compare(CompareOp::Gt, Expr::Var(v2), i64_lit(i32::MAX.into()));
    let mark = facts.push_flow_guard(&guard, false);
    assert_eq!(facts.range(&factor), (Some(0), Some(524_287)));
    assert_eq!(facts.range(&Expr::Var(v2)), (Some(0), Some(2_147_479_552)));
    facts.pop_guards(mark);
}

#[test]
fn rank4_coordinate_divisions_and_row_major_index_stay_within_work_budget() {
    use crate::program::KernelDomain;
    use crate::{Kernel, Stage, StageSpan, StageWork};

    let to_i64 = |e| expr::convert(e, ScalarType::I64);
    let to_u32 = |e| expr::convert(e, ScalarType::U32);
    let ext = |buffer: &str, axis: u8| Expr::ExtentOf {
        buffer: buffer.into(),
        axis,
    };

    let lane = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            expr::convert(Expr::GroupId(Axis::X), ScalarType::U64),
            expr::convert(Expr::GroupSize(Axis::X), ScalarType::U64),
        ),
        expr::convert(Expr::ThreadId(Axis::X), ScalarType::U64),
    );
    let total = Expr::arith(
        ArithOp::Mul,
        Expr::arith(
            ArithOp::Mul,
            Expr::arith(
                ArithOp::Mul,
                expr::convert(ext("b2", 0), ScalarType::U64),
                expr::convert(ext("b2", 1), ScalarType::U64),
            ),
            expr::convert(ext("b2", 2), ScalarType::U64),
        ),
        expr::convert(ext("b2", 3), ScalarType::U64),
    );

    let q1 = to_i64(Expr::arith(
        ArithOp::Div,
        to_u32(to_i64(lane.clone())),
        to_u32(to_i64(ext("b2", 3))),
    ));
    let q2 = to_i64(Expr::arith(
        ArithOp::Div,
        to_u32(q1.clone()),
        to_u32(to_i64(ext("b2", 2))),
    ));
    let g_expr = to_i64(Expr::arith(
        ArithOp::Div,
        to_u32(q2.clone()),
        to_u32(to_i64(ext("b2", 1))),
    ));
    let h_expr = to_i64(Expr::arith(
        ArithOp::Rem,
        to_u32(q2),
        to_u32(to_i64(ext("b2", 1))),
    ));
    let i_expr = to_i64(Expr::arith(
        ArithOp::Rem,
        to_u32(q1),
        to_u32(to_i64(ext("b2", 2))),
    ));
    let j_expr = to_i64(Expr::arith(
        ArithOp::Rem,
        to_u32(to_i64(lane.clone())),
        to_u32(to_i64(ext("b2", 3))),
    ));

    let (vg, vh, vi, vj) = (VarId(1), VarId(2), VarId(3), VarId(4));
    let (t0, t1, t2, t3, t4, t5) = (
        VarId(10),
        VarId(11),
        VarId(12),
        VarId(13),
        VarId(14),
        VarId(15),
    );
    let body = vec![
        Stmt::Var {
            var: vg,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: vh,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: vi,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: vj,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Ge, lane, total),
            then_block: vec![Stmt::Return],
            else_block: vec![
                Stmt::Assign {
                    var: vg,
                    value: g_expr,
                },
                Stmt::Assign {
                    var: vh,
                    value: h_expr,
                },
                Stmt::Assign {
                    var: vi,
                    value: i_expr,
                },
                Stmt::Assign {
                    var: vj,
                    value: j_expr,
                },
                Stmt::Let {
                    var: t0,
                    value: Expr::arith(ArithOp::Mul, Expr::Var(vg), to_i64(ext("b0", 1))),
                },
                Stmt::Let {
                    var: t1,
                    value: Expr::arith(ArithOp::Add, Expr::Var(t0), Expr::Var(vh)),
                },
                Stmt::Let {
                    var: t2,
                    value: Expr::arith(ArithOp::Mul, Expr::Var(t1), to_i64(ext("b0", 2))),
                },
                Stmt::Let {
                    var: t3,
                    value: Expr::arith(ArithOp::Add, Expr::Var(t2), Expr::Var(vi)),
                },
                Stmt::Let {
                    var: t4,
                    value: Expr::arith(ArithOp::Mul, Expr::Var(t3), to_i64(ext("b0", 3))),
                },
                Stmt::Let {
                    var: t5,
                    value: Expr::arith(ArithOp::Add, Expr::Var(t4), Expr::Var(vj)),
                },
                Stmt::Store {
                    target: Place::Buffer {
                        param: "b2".into(),
                        index: Box::new(Expr::Var(t5)),
                    },
                    value: Expr::Const(Constant::Float {
                        value: 0.0,
                        ty: ScalarType::F32,
                    }),
                    width: AccessWidth::W1,
                    policy: StorePolicy::Plain,
                    align: AlignFact::Element,
                },
                Stmt::Return,
            ],
        },
    ];
    let params = vec![
        Param::buffer("b0", ScalarType::F32, Access::Read),
        Param::buffer("b2", ScalarType::F32, Access::ReadWrite),
        Param::extent("b0", 1),
        Param::extent("b0", 2),
        Param::extent("b0", 3),
        Param::extent("b2", 0),
        Param::extent("b2", 1),
        Param::extent("b2", 2),
        Param::extent("b2", 3),
    ];
    let assumptions = vec![
        Expr::compare(CompareOp::Eq, ext("b0", 1), i64_lit(3)),
        Expr::compare(CompareOp::Eq, ext("b0", 2), i64_lit(256)),
        Expr::compare(CompareOp::Eq, ext("b0", 3), i64_lit(256)),
        Expr::compare(CompareOp::Eq, ext("b2", 0), i64_lit(5)),
        Expr::compare(CompareOp::Eq, ext("b2", 1), i64_lit(3)),
        Expr::compare(CompareOp::Eq, ext("b2", 1), ext("b0", 1)),
        Expr::compare(CompareOp::Eq, ext("b2", 2), i64_lit(256)),
        Expr::compare(CompareOp::Eq, ext("b2", 2), ext("b0", 2)),
        Expr::compare(CompareOp::Eq, ext("b2", 3), i64_lit(256)),
        Expr::compare(CompareOp::Eq, ext("b2", 3), ext("b2", 2)),
    ];
    let launch = Launch {
        workgroup: [Size::Literal(64), Size::Literal(1), Size::Literal(1)],
        grid: [
            Size::DivCeil(
                Box::new(Size::Mul(
                    Box::new(Size::Mul(
                        Box::new(Size::Mul(
                            Box::new(Size::Extent {
                                buffer: "b2".into(),
                                axis: 0,
                            }),
                            Box::new(Size::Extent {
                                buffer: "b2".into(),
                                axis: 1,
                            }),
                        )),
                        Box::new(Size::Extent {
                            buffer: "b2".into(),
                            axis: 2,
                        }),
                    )),
                    Box::new(Size::Extent {
                        buffer: "b2".into(),
                        axis: 3,
                    }),
                )),
                Box::new(Size::Literal(64)),
            ),
            Size::Literal(1),
            Size::Literal(1),
        ],
    };
    let stage = Stage {
        wide_buffers: Vec::new(),
        launch,
        work: StageWork::Kernel(Kernel {
            signature: params.clone(),
            domain: KernelDomain::Lane,
            name: "rank4_coord_index".into(),
            params,
            shared: Vec::new(),
            private: Vec::new(),
            body,
            assumptions,
        }),
        span: StageSpan::default(),
    };
    assert_eq!(
        crate::carrier::wide_carrier_sites(&stage, &[]),
        Vec::<&'static str>::new(),
        "nested rank-4 coordinate divisions and row-major index must not exhaust range_work"
    );
}

#[test]
fn symbolic_extent_div_ceil_launch_proves_32_bit_lane_and_linear_transpose_index() {
    let ext = |buffer: &str, axis: u8| Expr::ExtentOf {
        buffer: buffer.into(),
        axis,
    };
    let as_u64 = |e: Expr| expr::convert(e, ScalarType::U64);
    let lane_expr = expr::add(
        expr::mul(
            as_u64(Expr::GroupId(Axis::X)),
            as_u64(Expr::GroupSize(Axis::X)),
        ),
        as_u64(Expr::ThreadId(Axis::X)),
    );

    // 1D and 2D distinct-axis div_ceil(extent, 64) launches keep lane <= u32::MAX.
    for grid in [
        Size::extent("a", 0).div_ceil(Size::lit(64)),
        Size::Mul(
            Box::new(Size::extent("a", 0)),
            Box::new(Size::extent("a", 1)),
        )
        .div_ceil(Size::lit(64)),
    ] {
        let launch = Launch::linear(Size::lit(64), grid);
        let mut facts = Facts::analyze(&Block::new(), &params(), Some(&launch));
        let (lo, hi) = facts.range(&lane_expr);
        assert_eq!(lo, Some(0));
        assert!(
            hi.is_some_and(|v| v <= i128::from(u32::MAX)),
            "div_ceil(INDEX_LIMIT, 64) launch must bound lane to u32::MAX, got ({lo:?}, {hi:?})"
        );
    }

    // A repeated-axis grid product has no INDEX_LIMIT proof and must stay > u32::MAX.
    let repeated_grid = Size::Mul(
        Box::new(Size::extent("a", 0)),
        Box::new(Size::extent("a", 0)),
    )
    .div_ceil(Size::lit(64));
    let launch = Launch::linear(Size::lit(64), repeated_grid);
    let mut facts = Facts::analyze(&Block::new(), &params(), Some(&launch));
    let (_, hi) = facts.range(&lane_expr);
    assert!(
        hi.is_some_and(|v| v > i128::from(u32::MAX)),
        "repeated-axis launch must not claim a 32-bit lane bound, got {hi:?}"
    );

    // Linear transpose index `c * M + r` over distinct axes stays in [0, INDEX_LIMIT - 1],
    // including across equality assumptions `o.0 == a.1` and `o.1 == a.0`.
    let total = expr::mul(as_u64(ext("a", 0)), as_u64(ext("a", 1)));
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: lane_expr,
        },
        Stmt::Let {
            var: VarId(1),
            value: Expr::arith(ArithOp::Div, var(0), as_u64(ext("a", 1))),
        },
        Stmt::Let {
            var: VarId(2),
            value: Expr::arith(ArithOp::Rem, var(0), as_u64(ext("a", 1))),
        },
    ];
    let assumptions = vec![
        Expr::compare(CompareOp::Eq, ext("o", 0), ext("a", 1)),
        Expr::compare(CompareOp::Eq, ext("o", 1), ext("a", 0)),
    ];
    let launch_2d = Launch::linear(
        Size::lit(64),
        Size::Mul(
            Box::new(Size::extent("a", 0)),
            Box::new(Size::extent("a", 1)),
        )
        .div_ceil(Size::lit(64)),
    );
    let mut facts =
        Facts::analyze_with_assumptions(&body, &params(), Some(&launch_2d), &assumptions);
    let mark = facts.push_flow_guard(&Expr::compare(CompareOp::Ge, var(0), total), false);
    facts.pin_let(
        VarId(1),
        &Expr::arith(ArithOp::Div, var(0), as_u64(ext("a", 1))),
    );
    facts.pin_let(
        VarId(2),
        &Expr::arith(ArithOp::Rem, var(0), as_u64(ext("a", 1))),
    );

    let transposed = expr::add(expr::mul(var(2), as_u64(ext("o", 1))), var(1));
    assert_eq!(
        facts.range(&transposed),
        (Some(0), Some(i128::from(INDEX_LIMIT) - 1))
    );

    // Wide constant multiplication plus zero stays wide (2^32).
    let wide = expr::add(
        expr::mul(
            Expr::Const(Constant::Int {
                ty: ScalarType::U64,
                value: 65536,
            }),
            Expr::Const(Constant::Int {
                ty: ScalarType::U64,
                value: 65536,
            }),
        ),
        Expr::Const(Constant::Int {
            ty: ScalarType::U64,
            value: 0,
        }),
    );
    assert_eq!(facts.range(&wide), (Some(1_i128 << 32), Some(1_i128 << 32)));
    facts.pop_guards(mark);
}

/// The chain, the lane guard and the loop of the chained-guard tests: the
/// leaf condition the first conjunct states is `rows ∈ 1 … rows_high`, the
/// second is `packed ∈ 4 … packed_high`, and `row * packed` feeds a load
/// inside the loop. `extra` runs before the loop (a reassignment, say).
fn chain_stage(rows_high: i128, packed_high: Expr, extra: Vec<Stmt>) -> Stage {
    use crate::program::KernelDomain;
    use crate::types::ElemType;

    let rows = expr::extent_of("b0", 0);
    let packed = expr::extent_of("b0", 1);
    let params = vec![
        Param::Buffer {
            name: "b0".to_owned(),
            elem: ElemType::Value(Type::Scalar(ScalarType::U32)),
            access: Access::ReadWrite,
            align: AlignFact::Element,
        },
        Param::extent("b0", 0),
        Param::extent("b0", 1),
        Param::Buffer {
            name: "b1".to_owned(),
            elem: ElemType::Value(Type::Scalar(ScalarType::F32)),
            access: Access::ReadWrite,
            align: AlignFact::Element,
        },
        Param::extent("b1", 0),
    ];
    let to_i64 = |value: Expr| Expr::Convert {
        value: Box::new(value),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: crate::ir::Rounding::NearestEven,
    };
    let rows_i64 = to_i64(rows.clone());
    let packed_i64 = to_i64(packed.clone());
    let launch = Launch::linear(Size::lit(64), Size::extent("b1", 0));

    let mut body = vec![
        Stmt::Var {
            var: VarId(10),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Var {
            var: VarId(11),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::If {
            cond: Expr::Arith(
                ArithOp::And,
                Box::new(Expr::compare(CompareOp::Ge, rows_i64.clone(), i64_lit(1))),
                Box::new(Expr::compare(
                    CompareOp::Le,
                    rows_i64.clone(),
                    i64_lit(rows_high),
                )),
            ),
            then_block: vec![Stmt::Assign {
                var: VarId(10),
                value: Expr::Arith(
                    ArithOp::And,
                    Box::new(Expr::compare(CompareOp::Ge, packed_i64.clone(), i64_lit(4))),
                    Box::new(Expr::compare(
                        CompareOp::Le,
                        packed_i64.clone(),
                        packed_high,
                    )),
                ),
            }],
            else_block: vec![Stmt::Assign {
                var: VarId(10),
                value: Expr::Const(Constant::Bool(false)),
            }],
        },
        Stmt::If {
            cond: var(10),
            then_block: vec![Stmt::Assign {
                var: VarId(11),
                value: Expr::Const(Constant::Bool(true)),
            }],
            else_block: vec![Stmt::Assign {
                var: VarId(11),
                value: Expr::Const(Constant::Bool(false)),
            }],
        },
        Stmt::If {
            cond: Expr::Unary(crate::ir::UnaryOp::Not, Box::new(var(11))),
            then_block: vec![fault()],
            else_block: Vec::new(),
        },
    ];
    body.extend(extra);
    body.extend(vec![
        Stmt::Var {
            var: VarId(12),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(30),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(31),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Var {
            var: VarId(40),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(41),
            ty: Type::Scalar(ScalarType::U32),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Ge, lane(), to_i64(expr::extent_of("b1", 0))),
            then_block: vec![Stmt::Return],
            else_block: vec![Stmt::Assign {
                var: VarId(12),
                value: to_i64(lane()),
            }],
        },
        Stmt::Assign {
            var: VarId(30),
            value: i64_lit(0),
        },
        Stmt::Loop {
            body: vec![
                Stmt::Let {
                    var: VarId(31),
                    value: Expr::compare(CompareOp::Lt, var(30), rows_i64.clone()),
                },
                Stmt::If {
                    cond: var(31),
                    then_block: vec![
                        Stmt::Let {
                            var: VarId(40),
                            value: expr::mul(var(12), packed_i64.clone()),
                        },
                        Stmt::Let {
                            var: VarId(41),
                            value: Expr::Load {
                                from: Place::Buffer {
                                    param: "b0".to_owned(),
                                    index: Box::new(var(40)),
                                },
                                width: AccessWidth::W1,
                                align: AlignFact::Element,
                            },
                        },
                    ],
                    else_block: vec![Stmt::Break],
                },
            ],
        },
    ]);
    Stage {
        wide_buffers: Vec::new(),
        work: StageWork::Kernel(Kernel {
            signature: params.clone(),
            domain: KernelDomain::Lane,
            name: "k".to_owned(),
            params,
            shared: Vec::new(),
            private: Vec::new(),
            body,
            assumptions: Vec::new(),
        }),
        launch,
        span: StageSpan::default(),
    }
}

#[test]
fn a_chained_arm_written_condition_bounds_the_extents_its_chain_guards() {
    // One source `assert a and b panic` lowers to a chain of bool-slot writes
    // per arm (`if a { v = b } else { v = false }`, …, `if not(v) { fault }`)
    // rather than one nested guard, so no single `If` condition carries the
    // conjuncts. The bounds each conjunct states must still reach the loop
    // bodies that follow the chain: the non-constant def of a chain slot is
    // the value the final guard asserts, written under the enclosing
    // conditions the chain recorded.
    let bounded_stage = chain_stage(4096, i64_lit(16384), Vec::new());
    let launch = bounded_stage.launch.clone();
    let mut facts =
        Facts::analyze_kernel(bounded_stage.kernel().expect("kernel stage"), Some(&launch));
    let mark = facts.push_flow_guard(
        &Expr::Unary(crate::ir::UnaryOp::Not, Box::new(var(11))),
        false,
    );
    assert_eq!(
        facts.range(&Expr::Convert {
            value: Box::new(expr::extent_of("b0", 1)),
            to: ScalarType::I64,
            policy: StorePolicy::Plain,
            rounding: crate::ir::Rounding::NearestEven,
        }),
        (Some(4), Some(16384)),
        "the chain's final guard must bound the extent its conjunct states"
    );
    facts.pop_guards(mark);
    assert!(
        crate::carrier::wide_carrier_sites(&bounded_stage, &[]).is_empty(),
        "a chain-guarded extent must eliminate the wide-integer-carrier requirement: {:?}",
        crate::carrier::wide_carrier_sites(&bounded_stage, &[])
    );

    // The same chain whose conjuncts state no useful bound: the stride
    // product needs the wide carrier.
    let unbounded = chain_stage(i64::MAX as i128, i64_lit(i64::MAX as i128), Vec::new());
    assert!(
        !crate::carrier::wide_carrier_sites(&unbounded, &[]).is_empty(),
        "without a stated bound the stride product still needs the wide carrier"
    );
}

#[test]
fn a_chain_leaf_over_a_reassigned_variable_implies_nothing() {
    // The chain's leaf conditions are replayed far from the def: one over a
    // variable the kernel reassigns afterwards must be refused, or the
    // def-time value would bound the loop past its write.
    let reassigning = vec![
        Stmt::Var {
            var: VarId(20),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(20),
            value: i64_lit(16384),
        },
        Stmt::Assign {
            var: VarId(20),
            value: i64_lit(1),
        },
    ];
    let stage = chain_stage(
        i64::MAX as i128,
        // The second conjunct's high side is the reassigned variable.
        var(20),
        reassigning,
    );
    assert!(
        !crate::carrier::wide_carrier_sites(&stage, &[]).is_empty(),
        "a leaf over a reassigned variable must leave the wide-carrier requirement: {:?}",
        crate::carrier::wide_carrier_sites(&stage, &[])
    );
}

#[test]
fn a_chain_slot_without_an_excluded_constant_implies_nothing() {
    // A slot the guard does not force (no def is the constant opposite of
    // the branch) proves no def context: the guard holds without any def
    // being written under it.
    use crate::program::KernelDomain;
    use crate::types::ElemType;
    use crate::{Kernel, Stage, StageSpan, StageWork};

    let rows = expr::extent_of("b0", 0);
    let packed = expr::extent_of("b0", 1);
    let params = vec![
        Param::Buffer {
            name: "b0".to_owned(),
            elem: ElemType::Value(Type::Scalar(ScalarType::U32)),
            access: Access::ReadWrite,
            align: AlignFact::Element,
        },
        Param::extent("b0", 0),
        Param::extent("b0", 1),
        Param::Buffer {
            name: "b1".to_owned(),
            elem: ElemType::Value(Type::Scalar(ScalarType::F32)),
            access: Access::ReadWrite,
            align: AlignFact::Element,
        },
        Param::extent("b1", 0),
    ];
    let to_i64 = |value: Expr| Expr::Convert {
        value: Box::new(value),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: crate::ir::Rounding::NearestEven,
    };
    let rows_i64 = to_i64(rows.clone());
    let packed_i64 = to_i64(packed.clone());
    // The middle slot has one def only, so the final guard excludes nothing.
    let body = vec![
        Stmt::Var {
            var: VarId(10),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Var {
            var: VarId(11),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Le, rows_i64.clone(), i64_lit(4096)),
            then_block: vec![Stmt::Assign {
                var: VarId(10),
                value: Expr::compare(CompareOp::Le, packed_i64.clone(), i64_lit(16384)),
            }],
            else_block: vec![Stmt::Assign {
                var: VarId(10),
                value: Expr::Const(Constant::Bool(false)),
            }],
        },
        // `if v10 { v11 = true }` — and no else arm.
        Stmt::If {
            cond: var(10),
            then_block: vec![Stmt::Assign {
                var: VarId(11),
                value: Expr::Const(Constant::Bool(true)),
            }],
            else_block: Vec::new(),
        },
        Stmt::If {
            cond: Expr::Unary(crate::ir::UnaryOp::Not, Box::new(var(11))),
            then_block: vec![fault()],
            else_block: Vec::new(),
        },
        Stmt::Var {
            var: VarId(12),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(30),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(31),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Var {
            var: VarId(40),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(41),
            ty: Type::Scalar(ScalarType::U32),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Ge, lane(), to_i64(expr::extent_of("b1", 0))),
            then_block: vec![Stmt::Return],
            else_block: vec![Stmt::Assign {
                var: VarId(12),
                value: to_i64(lane()),
            }],
        },
        Stmt::Assign {
            var: VarId(30),
            value: i64_lit(0),
        },
        Stmt::Loop {
            body: vec![
                Stmt::Let {
                    var: VarId(31),
                    value: Expr::compare(CompareOp::Lt, var(30), rows_i64.clone()),
                },
                Stmt::If {
                    cond: var(31),
                    then_block: vec![
                        Stmt::Let {
                            var: VarId(40),
                            value: expr::mul(var(12), packed_i64.clone()),
                        },
                        Stmt::Let {
                            var: VarId(41),
                            value: Expr::Load {
                                from: Place::Buffer {
                                    param: "b0".to_owned(),
                                    index: Box::new(var(40)),
                                },
                                width: AccessWidth::W1,
                                align: AlignFact::Element,
                            },
                        },
                    ],
                    else_block: vec![Stmt::Break],
                },
            ],
        },
    ];
    let launch = Launch::linear(Size::lit(64), Size::extent("b1", 0));
    let stage = Stage {
        wide_buffers: Vec::new(),
        work: StageWork::Kernel(Kernel {
            signature: params.clone(),
            domain: KernelDomain::Lane,
            name: "k".to_owned(),
            params,
            shared: Vec::new(),
            private: Vec::new(),
            body,
            assumptions: Vec::new(),
        }),
        launch,
        span: StageSpan::default(),
    };
    assert!(
        !crate::carrier::wide_carrier_sites(&stage, &[]).is_empty(),
        "a slot without an excluded constant must leave the wide-carrier requirement: {:?}",
        crate::carrier::wide_carrier_sites(&stage, &[])
    );
}

#[test]
fn chained_disjunction_else_arm_proves_affine_i64_add_without_wide_carrier() {
    use crate::program::KernelDomain;
    let to_i64 = |e: Expr| expr::convert(e, ScalarType::I64);
    let params = vec![
        Param::Buffer {
            name: "b0".to_owned(),
            elem: ScalarType::I32.into(),
            access: Access::ReadWrite,
            align: AlignFact::Element,
        },
        Param::Extent {
            buffer: "b0".to_owned(),
            axis: 0,
        },
        Param::Extent {
            buffer: "b0".to_owned(),
            axis: 1,
        },
    ];
    let lane_u64 = expr::add(
        expr::mul(
            expr::convert(Expr::GroupId(Axis::X), ScalarType::U64),
            expr::convert(Expr::GroupSize(Axis::X), ScalarType::U64),
        ),
        expr::convert(Expr::ThreadId(Axis::X), ScalarType::U64),
    );
    let rows_i64 = to_i64(expr::extent_of("b0", 0));
    let cols_i64 = to_i64(expr::extent_of("b0", 1));
    let lane_u32 = expr::convert(to_i64(lane_u64.clone()), ScalarType::U32);
    let cols_u32 = expr::convert(cols_i64.clone(), ScalarType::U32);
    let r = to_i64(expr::div(lane_u32.clone(), cols_u32.clone()));
    let c = to_i64(expr::rem(lane_u32, cols_u32));
    let cell_index = expr::add(expr::mul(r.clone(), cols_i64.clone()), c.clone());
    let affine = expr::rem(
        expr::add(
            expr::add(
                expr::mul(i64_lit(7), r.clone()),
                expr::mul(i64_lit(11), c.clone()),
            ),
            i64_lit(3),
        ),
        i64_lit(256),
    );
    let body = vec![
        Stmt::Var {
            var: VarId(19),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Var {
            var: VarId(22),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Var {
            var: VarId(29),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::If {
            cond: Expr::compare(
                CompareOp::Ge,
                lane_u64,
                expr::mul(
                    expr::convert(rows_i64.clone(), ScalarType::U64),
                    expr::convert(cols_i64.clone(), ScalarType::U64),
                ),
            ),
            then_block: vec![Stmt::Return],
            else_block: vec![
                Stmt::If {
                    cond: Expr::compare(CompareOp::Eq, r.clone(), i64_lit(0)),
                    then_block: vec![Stmt::Assign {
                        var: VarId(19),
                        value: Expr::Const(Constant::Bool(true)),
                    }],
                    else_block: vec![Stmt::Assign {
                        var: VarId(19),
                        value: Expr::compare(CompareOp::Eq, c.clone(), i64_lit(0)),
                    }],
                },
                Stmt::If {
                    cond: var(19),
                    then_block: vec![Stmt::Assign {
                        var: VarId(22),
                        value: Expr::Const(Constant::Bool(true)),
                    }],
                    else_block: vec![Stmt::Assign {
                        var: VarId(22),
                        value: Expr::compare(CompareOp::Eq, r, expr::sub(rows_i64, i64_lit(1))),
                    }],
                },
                Stmt::If {
                    cond: var(22),
                    then_block: vec![Stmt::Assign {
                        var: VarId(29),
                        value: Expr::Const(Constant::Bool(true)),
                    }],
                    else_block: vec![Stmt::Assign {
                        var: VarId(29),
                        value: Expr::compare(CompareOp::Eq, c, expr::sub(cols_i64, i64_lit(1))),
                    }],
                },
                Stmt::If {
                    cond: var(29),
                    then_block: vec![Stmt::Store {
                        target: Place::Buffer {
                            param: "b0".to_owned(),
                            index: Box::new(cell_index.clone()),
                        },
                        value: expr::lit_i32(0),
                        width: AccessWidth::W1,
                        policy: StorePolicy::Plain,
                        align: AlignFact::Element,
                    }],
                    else_block: vec![Stmt::Store {
                        target: Place::Buffer {
                            param: "b0".to_owned(),
                            index: Box::new(cell_index),
                        },
                        value: expr::convert(affine, ScalarType::I32),
                        width: AccessWidth::W1,
                        policy: StorePolicy::Plain,
                        align: AlignFact::Element,
                    }],
                },
                Stmt::Return,
            ],
        },
    ];
    let launch = Launch::linear(
        Size::lit(64),
        Size::DivCeil(
            Box::new(Size::Mul(
                Box::new(Size::extent("b0", 0)),
                Box::new(Size::extent("b0", 1)),
            )),
            Box::new(Size::lit(64)),
        ),
    );
    let stage = Stage {
        wide_buffers: Vec::new(),
        work: StageWork::Kernel(Kernel {
            signature: params.clone(),
            domain: KernelDomain::Lane,
            name: "k7".to_owned(),
            params,
            shared: Vec::new(),
            private: Vec::new(),
            body,
            assumptions: Vec::new(),
        }),
        launch,
        span: StageSpan::default(),
    };
    assert!(
        crate::carrier::wide_carrier_sites(&stage, &[]).is_empty(),
        "affine coordinate arithmetic under chained border guards must fit i64: {:?}",
        crate::carrier::wide_carrier_sites(&stage, &[])
    );
}

#[test]
fn chained_conjunction_preserves_outermost_slot_bound() {
    use crate::program::KernelDomain;
    let params = vec![
        Param::Buffer {
            name: "b0".to_owned(),
            elem: ScalarType::I32.into(),
            access: Access::ReadWrite,
            align: AlignFact::Element,
        },
        Param::Scalar {
            name: "s0".to_owned(),
            ty: Type::Scalar(ScalarType::I64),
        },
        Param::Scalar {
            name: "s1".to_owned(),
            ty: Type::Scalar(ScalarType::I64),
        },
        Param::Scalar {
            name: "s2".to_owned(),
            ty: Type::Scalar(ScalarType::I64),
        },
    ];
    let s0 = expr::scalar_of("s0");
    let s1 = expr::scalar_of("s1");
    let s2 = expr::scalar_of("s2");
    // Three-conjunct chain where the third conjunct (`s2 <= 1024`) lives in the
    // outermost slot `v11`: resolving `v10` must keep `v11`'s own value `s2 <= 1024`.
    let body = vec![
        Stmt::Var {
            var: VarId(10),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Var {
            var: VarId(11),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Ge, s0.clone(), i64_lit(0)),
            then_block: vec![Stmt::Assign {
                var: VarId(10),
                value: Expr::compare(CompareOp::Le, s1.clone(), i64_lit(1024)),
            }],
            else_block: vec![Stmt::Assign {
                var: VarId(10),
                value: Expr::Const(Constant::Bool(false)),
            }],
        },
        Stmt::If {
            cond: var(10),
            then_block: vec![Stmt::Assign {
                var: VarId(11),
                value: Expr::compare(CompareOp::Le, s2.clone(), i64_lit(1024)),
            }],
            else_block: vec![Stmt::Assign {
                var: VarId(11),
                value: Expr::Const(Constant::Bool(false)),
            }],
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Ge, s1.clone(), i64_lit(0)),
            then_block: vec![Stmt::If {
                cond: Expr::compare(CompareOp::Ge, s2.clone(), i64_lit(0)),
                then_block: vec![Stmt::If {
                    cond: var(11),
                    then_block: vec![Stmt::Store {
                        target: Place::Buffer {
                            param: "b0".to_owned(),
                            index: Box::new(i64_lit(0)),
                        },
                        value: expr::convert(expr::mul(s1, s2), ScalarType::I32),
                        width: AccessWidth::W1,
                        policy: StorePolicy::Plain,
                        align: AlignFact::Element,
                    }],
                    else_block: Vec::new(),
                }],
                else_block: Vec::new(),
            }],
            else_block: Vec::new(),
        },
    ];
    let stage = Stage {
        wide_buffers: Vec::new(),
        work: StageWork::Kernel(Kernel {
            signature: params.clone(),
            domain: KernelDomain::Lane,
            name: "k".to_owned(),
            params,
            shared: Vec::new(),
            private: Vec::new(),
            body,
            assumptions: Vec::new(),
        }),
        launch: Launch::linear(Size::lit(1), Size::lit(1)),
        span: StageSpan::default(),
    };
    assert!(
        crate::carrier::wide_carrier_sites(&stage, &[]).is_empty(),
        "outermost conjunct of a chained bool guard must remain active: {:?}",
        crate::carrier::wide_carrier_sites(&stage, &[])
    );
}

#[test]
fn bounded_row_times_distinct_extent_preserves_signed_route_bound() {
    let extent = |axis| Expr::ExtentOf {
        buffer: "a".into(),
        axis,
    };
    let row = expr::add(
        expr::mul(i64_lit(i128::from(i32::MAX)), extent(1)),
        expr::rem(expr::thread_x(), extent(1)),
    );
    let mut facts = Facts::standalone();
    let distinct = expr::mul(row.clone(), extent(2));
    assert!(facts.proven_in(&distinct, 0, i128::from(i64::MAX)));
    let repeated = expr::mul(row.clone(), extent(1));
    assert!(!facts.proven_in(&repeated, 0, i128::from(i64::MAX)));
    let out_of_domain = expr::mul(
        expr::add(
            expr::mul(i64_lit(i128::from(u32::MAX)), extent(1)),
            expr::rem(expr::thread_x(), extent(1)),
        ),
        extent(2),
    );
    assert!(!facts.proven_in(&out_of_domain, 0, i128::from(i64::MAX)));
    let negative = expr::mul(
        expr::add(
            expr::mul(i64_lit(-1), extent(1)),
            expr::rem(expr::thread_x(), extent(1)),
        ),
        extent(2),
    );
    assert!(!facts.proven_in(&negative, 0, i128::from(i64::MAX)));
}

#[test]
fn select_bool_wrapper_and_sum_flow_guard_prove_offset_slice_bounds() {
    let offset = expr::scalar_of("offset");
    let base_var = VarId(1);
    let cond_ge = Expr::compare(CompareOp::Ge, offset.clone(), i64_lit(0));
    let cond_le = Expr::compare(CompareOp::Le, offset.clone(), i64_lit(16_777_215));
    let wrapped = Expr::Select {
        cond: Box::new(Expr::Select {
            cond: Box::new(Expr::arith(ArithOp::And, cond_ge, cond_le)),
            then: Box::new(Expr::Const(Constant::Bool(true))),
            otherwise: Box::new(Expr::Const(Constant::Bool(false))),
        }),
        then: Box::new(Expr::Const(Constant::Bool(true))),
        otherwise: Box::new(Expr::Const(Constant::Bool(false))),
    };
    let mut facts = Facts::analyze(&Block::new(), &params(), None);
    let m1 = facts.push_flow_guard(&wrapped, true);
    assert_eq!(facts.range(&offset), (Some(0), Some(16_777_215)));
    let base_expr = expr::add(offset.clone(), i64_lit(0));
    facts.pin_let(base_var, &base_expr);
    let sum_guard = Expr::compare(
        CompareOp::Le,
        expr::add(Expr::Var(base_var), i64_lit(128)),
        i64_lit(8192),
    );
    let m2 = facts.push_flow_guard(&sum_guard, true);
    assert_eq!(facts.range(&Expr::Var(base_var)), (Some(0), Some(8064)));
    facts.pop_guards(m2);
    facts.pop_guards(m1);
}

#[test]
fn chained_short_circuit_guard_narrows_scalar_param() {
    let b2_i32 = Param::Scalar {
        name: "b2".into(),
        ty: Type::Scalar(ScalarType::I32),
    };
    let s_b2 = expr::scalar_of("b2");
    let conv_b2 = Expr::Convert {
        value: Box::new(s_b2.clone()),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: crate::ir::Rounding::NearestEven,
    };
    let body = vec![
        Stmt::Var {
            var: VarId(14),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Var {
            var: VarId(17),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Var {
            var: VarId(21),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Var {
            var: VarId(29),
            ty: Type::Scalar(ScalarType::Bool),
        },
        Stmt::Let {
            var: VarId(7),
            value: conv_b2.clone(),
        },
        Stmt::Let {
            var: VarId(8),
            value: Expr::compare(CompareOp::Ge, Expr::Var(VarId(7)), i64_lit(0)),
        },
        Stmt::Let {
            var: VarId(9),
            value: Expr::Var(VarId(8)),
        },
        Stmt::If {
            cond: Expr::Var(VarId(9)),
            then_block: vec![
                Stmt::Let {
                    var: VarId(10),
                    value: conv_b2.clone(),
                },
                Stmt::Let {
                    var: VarId(11),
                    value: Expr::Var(VarId(10)),
                },
                Stmt::Let {
                    var: VarId(12),
                    value: Expr::compare(CompareOp::Le, Expr::Var(VarId(11)), i64_lit(16_777_215)),
                },
                Stmt::Let {
                    var: VarId(13),
                    value: Expr::Var(VarId(12)),
                },
                Stmt::Assign {
                    var: VarId(14),
                    value: Expr::Var(VarId(13)),
                },
            ],
            else_block: vec![Stmt::Assign {
                var: VarId(14),
                value: Expr::Const(Constant::Bool(false)),
            }],
        },
        Stmt::If {
            cond: Expr::Var(VarId(14)),
            then_block: vec![Stmt::Assign {
                var: VarId(17),
                value: Expr::Const(Constant::Bool(true)),
            }],
            else_block: vec![Stmt::Assign {
                var: VarId(17),
                value: Expr::Const(Constant::Bool(false)),
            }],
        },
        Stmt::If {
            cond: Expr::Var(VarId(17)),
            then_block: vec![Stmt::Assign {
                var: VarId(21),
                value: Expr::Const(Constant::Bool(true)),
            }],
            else_block: vec![Stmt::Assign {
                var: VarId(21),
                value: Expr::Const(Constant::Bool(false)),
            }],
        },
        Stmt::If {
            cond: Expr::Var(VarId(21)),
            then_block: vec![Stmt::Assign {
                var: VarId(29),
                value: Expr::Const(Constant::Bool(true)),
            }],
            else_block: vec![Stmt::Assign {
                var: VarId(29),
                value: Expr::Const(Constant::Bool(false)),
            }],
        },
    ];
    let mut facts = Facts::analyze_without_checks(&body, &[b2_i32], None);
    facts.pin_let(VarId(7), &conv_b2);
    facts.pin_let(
        VarId(8),
        &Expr::compare(CompareOp::Ge, Expr::Var(VarId(7)), i64_lit(0)),
    );
    facts.pin_let(VarId(9), &Expr::Var(VarId(8)));
    let m = facts.push_flow_guard(&Expr::Var(VarId(29)), true);
    assert_eq!(facts.range(&s_b2), (Some(0), Some(16_777_215)));
    assert_eq!(facts.range(&conv_b2), (Some(0), Some(16_777_215)));
    facts.pop_guards(m);
}

#[test]
fn fold_domain_index_is_bounded_for_exact_u64_row_address() {
    use crate::fold::{Domain, Fold, FoldOp, FoldOrder, FoldScope};
    use crate::size::Size;

    let sym_idx = VarId(1);
    let lit_idx = VarId(2);
    let body = vec![
        Stmt::Fold(Fold {
            op: FoldOp::Sum,
            ty: ScalarType::F32,
            domain: Domain {
                count: Size::Mul(
                    Box::new(Size::extent("b0", 1)),
                    Box::new(Size::extent("b0", 2)),
                ),
                index: sym_idx,
                elem: Box::new(expr::lit_f32(0.0)),
            },
            scope: FoldScope::Serial,
            order: FoldOrder::defined(64),
            result: VarId(3),
        }),
        Stmt::Fold(Fold {
            op: FoldOp::Sum,
            ty: ScalarType::F32,
            domain: Domain {
                count: Size::lit(8),
                index: lit_idx,
                elem: Box::new(expr::lit_f32(0.0)),
            },
            scope: FoldScope::Serial,
            order: FoldOrder::defined(64),
            result: VarId(4),
        }),
    ];
    let params = vec![
        Param::buffer(
            "b0",
            crate::types::ElemType::Value(Type::Scalar(ScalarType::F32)),
            Access::Read,
        ),
        Param::extent("b0", 1),
        Param::extent("b0", 2),
    ];
    let mut facts = Facts::analyze(&body, &params, None);
    assert_eq!(
        facts.range(&Expr::Var(sym_idx)),
        (Some(0), Some(i128::from(u32::MAX)))
    );
    assert_eq!(facts.range(&Expr::Var(lit_idx)), (Some(0), Some(7)));

    let extent_1 = Expr::Convert {
        value: Box::new(expr::extent_of("b0", 1)),
        to: ScalarType::U64,
        policy: StorePolicy::Plain,
        rounding: crate::ir::Rounding::NearestEven,
    };
    let extent_2 = Expr::Convert {
        value: Box::new(expr::extent_of("b0", 2)),
        to: ScalarType::U64,
        policy: StorePolicy::Plain,
        rounding: crate::ir::Rounding::NearestEven,
    };
    let group_x = Expr::Convert {
        value: Box::new(expr::group_x()),
        to: ScalarType::U64,
        policy: StorePolicy::Plain,
        rounding: crate::ir::Rounding::NearestEven,
    };
    let local_idx = Expr::Convert {
        value: Box::new(Expr::Var(sym_idx)),
        to: ScalarType::U64,
        policy: StorePolicy::Plain,
        rounding: crate::ir::Rounding::NearestEven,
    };
    let row_addr = expr::add(expr::mul(group_x, expr::mul(extent_1, extent_2)), local_idx);
    assert!(facts.proven_in(&row_addr, 0, i128::from(u64::MAX)));
}
