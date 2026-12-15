//! The integer to `f32` rewrite: it fires only where the integer is proven to
//! be within binary64's exact integers, and there it changes no bit.

use super::exact_int_to_f32;
use radix_kir::build::expr::{self, add, convert, lit_int, mul, rem};
use radix_kir::ir::Constant;
use radix_kir::param::{Access, AlignFact, Param};
use radix_kir::types::Type;
use radix_kir::{Block, Expr, ScalarType, Stmt, VarId};

fn i64_lit(value: i128) -> Expr {
    lit_int(ScalarType::I64, value)
}

fn var(id: u32) -> Expr {
    Expr::Var(VarId(id))
}

/// The chain an explicit conversion to binary64 under one to `f32` writes.
fn via_f64(value: Expr) -> Expr {
    convert(convert(value, ScalarType::F64), ScalarType::F32)
}

fn lane() -> Expr {
    convert(
        add(mul(expr::group_x(), expr::group_size_x()), expr::thread_x()),
        ScalarType::I64,
    )
}

/// `v0 = <value>; v1 = via_f64(v0)`, the shape of the lowered body.
fn body(value: Expr, extra: Vec<Stmt>) -> Block {
    let mut block = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(0),
            value,
        },
    ];
    block.extend(extra);
    block.push(Stmt::Let {
        var: VarId(1),
        value: via_f64(var(0)),
    });
    block
}

fn converted(block: &Block) -> &Expr {
    match block.last() {
        Some(Stmt::Let { value, .. }) => value,
        other => panic!("the body ends in {other:?}"),
    }
}

fn is_single_rounding(value: &Expr) -> bool {
    matches!(
        value,
        Expr::Convert { value, to: ScalarType::F32, .. }
            if !matches!(value.as_ref(), Expr::Convert { to: ScalarType::F64, .. })
    )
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

#[test]
fn a_remainder_by_a_literal_is_proven() {
    // `(lane * 7 + wide) % 11`: the divisor bounds it whatever `wide` is.
    let value = rem(
        add(
            mul(lane(), i64_lit(7)),
            convert(expr::scalar_of("wide"), ScalarType::I64),
        ),
        i64_lit(11),
    );
    let mut block = body(value, Vec::new());
    exact_int_to_f32(&mut block, &params());
    assert!(is_single_rounding(converted(&block)), "{block:?}");
}

/// `%` is the floored remainder, which takes the divisor's sign: `-1 % b` is
/// `b - 1`. The dividend's size says nothing about the result's.
#[test]
fn a_remainder_is_bounded_by_its_divisor_alone() {
    // (-1) % (2^55 + 2^32 + 2^31) is 2^55 + 2^32 + 2^31 - 1, past 2^53.
    let divisor = (1_i128 << 55) + (1_i128 << 32) + (1_i128 << 31);
    let mut block = body(rem(i64_lit(-1), i64_lit(divisor)), Vec::new());
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(converted(&block)), "{block:?}");
    // The same dividend by a divisor it cannot bound.
    let mut block = body(
        rem(
            i64_lit(-1),
            convert(expr::scalar_of("wide"), ScalarType::I64),
        ),
        Vec::new(),
    );
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(converted(&block)), "{block:?}");
    // A small dividend does not make a wide divisor's remainder small, and a
    // small divisor still does.
    let mut block = body(rem(lane(), i64_lit(1 << 20)), Vec::new());
    exact_int_to_f32(&mut block, &params());
    assert!(is_single_rounding(converted(&block)), "{block:?}");
}

#[test]
fn a_lane_position_and_a_narrow_scalar_are_proven() {
    let value = add(lane(), convert(expr::scalar_of("narrow"), ScalarType::I64));
    let mut block = body(value, Vec::new());
    exact_int_to_f32(&mut block, &params());
    assert!(is_single_rounding(converted(&block)), "{block:?}");
}

/// A spanned launch gives the lane as the window's `first` word plus the
/// invocation's own position. The window is a two-lane `u32` vector, so both
/// words, and the lane they make, are within binary64's exact integers.
#[test]
fn a_lane_window_word_and_the_lane_it_gives_are_proven() {
    let word = |lane| {
        convert(
            expr::extract(expr::range_of("lanes"), lane),
            ScalarType::U64,
        )
    };
    for value in [
        convert(word(0), ScalarType::I64),
        convert(word(1), ScalarType::I64),
        add(convert(word(0), ScalarType::I64), lane()),
    ] {
        let mut block = body(value, Vec::new());
        exact_int_to_f32(&mut block, &params());
        assert!(is_single_rounding(converted(&block)), "{block:?}");
    }
}

/// `q` is a `u8` cell load in one arm of an `if` and the same load under a
/// nibble mask in the other: the variable's every value is a cell value, so
/// the binary64 hop is dropped on a target without binary64.
#[test]
fn a_u8_cell_masked_in_one_arm_of_an_if_is_proven() {
    let load = expr::load(expr::buffer_at("cells", lit_int(ScalarType::I64, 0)));
    let masked = expr::bit_and(
        load.clone(),
        convert(lit_int(ScalarType::I64, 15), ScalarType::U64),
    );
    let mut block = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::U8),
        },
        Stmt::Assign {
            var: VarId(0),
            value: lit_int(ScalarType::U8, 0),
        },
        Stmt::If {
            cond: Expr::Const(Constant::Bool(true)),
            then_block: vec![Stmt::Assign {
                var: VarId(0),
                value: load,
            }],
            else_block: vec![Stmt::Assign {
                var: VarId(0),
                value: masked,
            }],
        },
        Stmt::Let {
            var: VarId(1),
            value: via_f64(var(0)),
        },
    ];
    let mut cell_params = params();
    cell_params.push(Param::Buffer {
        name: "cells".to_owned(),
        elem: ScalarType::U8.into(),
        access: Access::Read,
        align: AlignFact::Element,
    });
    exact_int_to_f32(&mut block, &cell_params);
    assert!(is_single_rounding(converted(&block)), "{block:?}");
}

#[test]
fn a_full_width_scalar_is_not_proven() {
    let value = convert(expr::scalar_of("wide"), ScalarType::I64);
    let mut block = body(value, Vec::new());
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(converted(&block)), "{block:?}");
}

#[test]
fn a_product_past_the_exact_range_is_not_proven() {
    // 2^32 * 2^32 is past 2^53.
    let value = mul(lane(), lane());
    let mut block = body(value, Vec::new());
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(converted(&block)), "{block:?}");
}

#[test]
fn a_variable_that_grows_in_its_own_loop_is_not_proven() {
    // v0 = 0; v0 = v0 + 1: the second assignment reads the variable itself.
    let grow = Stmt::Assign {
        var: VarId(0),
        value: add(var(0), i64_lit(1)),
    };
    let mut block = body(i64_lit(0), vec![grow]);
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(converted(&block)), "{block:?}");
}

#[test]
fn a_counted_loop_variable_takes_the_bound_of_its_limits() {
    let mut block = vec![Stmt::For {
        var: VarId(2),
        from: i64_lit(0),
        to: i64_lit(1000),
        step: radix_kir::Size::lit(1),
        law: None,
        body: vec![Stmt::Let {
            var: VarId(3),
            value: via_f64(var(2)),
        }],
    }];
    exact_int_to_f32(&mut block, &params());
    let Stmt::For { body, .. } = &block[0] else {
        panic!("a loop");
    };
    assert!(is_single_rounding(converted(body)), "{body:?}");
}

/// The counted loop the lane lowering writes:
/// `v0 = 0; v1 = limit; loop { c = v0 < v1; b = c; if b { ...; n = v0 + 1; v0 = n } else { break } }`,
/// where the guarded block first converts the counter (`v6`), binds the step
/// (`v7`) and runs `inside` before the increment.
fn counted(limit: Expr, mut inside: Vec<Stmt>, step: Expr) -> Block {
    let mut guarded = vec![
        Stmt::Let {
            var: VarId(6),
            value: via_f64(var(0)),
        },
        Stmt::Let {
            var: VarId(7),
            value: step,
        },
    ];
    guarded.append(&mut inside);
    guarded.extend([
        Stmt::Let {
            var: VarId(4),
            value: add(var(0), var(7)),
        },
        Stmt::Assign {
            var: VarId(0),
            value: var(4),
        },
    ]);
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
                    value: Expr::Compare(
                        radix_kir::ir::CompareOp::Lt,
                        Box::new(var(0)),
                        Box::new(var(1)),
                    ),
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

/// The converted value inside the loop's guarded block.
fn counter_conversion(block: &Block) -> &Expr {
    let Some(Stmt::Loop { body }) = block.last() else {
        panic!("a loop");
    };
    let Some(Stmt::If { then_block, .. }) = body.last() else {
        panic!("a guarded block");
    };
    converted_at(&then_block[0])
}

fn converted_at(stmt: &Stmt) -> &Expr {
    match stmt {
        Stmt::Let { value, .. } => value,
        other => panic!("a conversion, not {other:?}"),
    }
}

/// A counter tested against a bounded limit and stepped up by a positive
/// literal only under that test stays within the limit plus a step.
#[test]
fn a_counter_stepped_under_its_own_bound_test_is_proven() {
    let mut block = counted(i64_lit(4), Vec::new(), i64_lit(1));
    exact_int_to_f32(&mut block, &params());
    assert!(is_single_rounding(counter_conversion(&block)), "{block:?}");
    // A limit that is a narrow scalar bounds it too.
    let mut block = counted(
        convert(expr::scalar_of("narrow"), ScalarType::I64),
        Vec::new(),
        i64_lit(2),
    );
    exact_int_to_f32(&mut block, &params());
    assert!(is_single_rounding(counter_conversion(&block)), "{block:?}");
}

/// Each way the proof can fail leaves the binary64 step.
#[test]
fn a_counter_without_the_whole_pattern_is_not_proven() {
    // The limit is a full-width scalar: nothing bounds the counter.
    let mut block = counted(
        convert(expr::scalar_of("wide"), ScalarType::I64),
        Vec::new(),
        i64_lit(1),
    );
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(counter_conversion(&block)), "{block:?}");
    // A step that is not a positive literal.
    for step in [i64_lit(0), i64_lit(-1), lane()] {
        let mut block = counted(i64_lit(4), Vec::new(), step);
        exact_int_to_f32(&mut block, &params());
        assert!(!is_single_rounding(counter_conversion(&block)), "{block:?}");
    }
    // A second assignment to the counter in the guarded block: it can pass the
    // limit before the increment.
    let again = Stmt::Assign {
        var: VarId(0),
        value: add(var(0), i64_lit(1 << 60)),
    };
    let mut block = counted(i64_lit(4), vec![again], i64_lit(1));
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(counter_conversion(&block)), "{block:?}");
}

/// The test must be the one just before the branch, on the counter itself: a
/// counter stepped under a test of some other variable has no bound.
#[test]
fn a_step_under_another_variables_test_is_not_proven() {
    let mut block = counted(i64_lit(4), Vec::new(), i64_lit(1));
    // Test v5 < v1 instead of v0 < v1.
    let Stmt::Loop { body } = block.last_mut().unwrap() else {
        panic!("a loop");
    };
    body[0] = Stmt::Let {
        var: VarId(2),
        value: Expr::Compare(
            radix_kir::ir::CompareOp::Lt,
            Box::new(var(5)),
            Box::new(var(1)),
        ),
    };
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(counter_conversion(&block)), "{block:?}");
}

/// `select(a < b, a, b)`.
fn min_of(a: Expr, b: Expr) -> Expr {
    Expr::Select {
        cond: Box::new(Expr::Compare(
            radix_kir::ir::CompareOp::Lt,
            Box::new(a.clone()),
            Box::new(b.clone()),
        )),
        then: Box::new(a),
        otherwise: Box::new(b),
    }
}

/// `select(a > b, a, b)`.
fn max_of(a: Expr, b: Expr) -> Expr {
    Expr::Select {
        cond: Box::new(Expr::Compare(
            radix_kir::ir::CompareOp::Gt,
            Box::new(a.clone()),
            Box::new(b.clone()),
        )),
        then: Box::new(a),
        otherwise: Box::new(b),
    }
}

/// A value clamped to `[0, 31]` is bounded by the clamp even when what it
/// clamps has no bound of its own: the wide scalar here is unbounded.
#[test]
fn a_clamp_bounds_a_value_that_has_no_bound_of_its_own() {
    let wide = convert(expr::scalar_of("wide"), ScalarType::I64);
    let clamped = min_of(i64_lit(31), max_of(i64_lit(0), wide.clone()));
    let mut block = body(clamped, Vec::new());
    exact_int_to_f32(&mut block, &params());
    assert!(is_single_rounding(converted(&block)), "{block:?}");
    // One side alone is not a bound.
    for half in [max_of(i64_lit(0), wide.clone()), min_of(i64_lit(31), wide)] {
        let mut block = body(half, Vec::new());
        exact_int_to_f32(&mut block, &params());
        assert!(!is_single_rounding(converted(&block)), "{block:?}");
    }
    // A clamp whose high end is past the exact range is not enough.
    let wide = convert(expr::scalar_of("wide"), ScalarType::I64);
    let clamped = min_of(i64_lit(1 << 60), max_of(i64_lit(0), wide));
    let mut block = body(clamped, Vec::new());
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(converted(&block)), "{block:?}");
}

/// `v0 = <value>; if v0 < low || v0 > high { fault }`, then the conversion.
fn range_checked_body(value: Expr, low: i128, high: i128, then_block: Vec<Stmt>) -> Block {
    use radix_kir::ir::{ArithOp, CompareOp};
    let test = Expr::Arith(
        ArithOp::Or,
        Box::new(Expr::Compare(
            CompareOp::Lt,
            Box::new(var(0)),
            Box::new(i64_lit(low)),
        )),
        Box::new(Expr::Compare(
            CompareOp::Gt,
            Box::new(var(0)),
            Box::new(i64_lit(high)),
        )),
    );
    body(
        value,
        vec![Stmt::If {
            cond: test,
            then_block,
            else_block: Vec::new(),
        }],
    )
}

fn fault() -> Stmt {
    Stmt::Fault(radix_kir::ir::FaultRecord {
        code: radix_kir::FAULT_FATAL_ARITHMETIC,
        detail: None,
    })
}

/// A variable the lowering range-checks where it stores a trapping integer
/// cell is within the check's range, whatever was assigned.
#[test]
fn a_range_checked_variable_is_bounded_by_its_check() {
    let wide = convert(expr::scalar_of("wide"), ScalarType::I64);
    let mut block = range_checked_body(wide.clone(), -(1 << 31), (1 << 31) - 1, vec![fault()]);
    exact_int_to_f32(&mut block, &params());
    assert!(is_single_rounding(converted(&block)), "{block:?}");
    // The check must end the thread, or it bounds nothing.
    let mut block = range_checked_body(wide.clone(), -(1 << 31), (1 << 31) - 1, Vec::new());
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(converted(&block)), "{block:?}");
    // A range past the exact integers is not a bound.
    let mut block = range_checked_body(wide.clone(), -(1 << 60), 1 << 60, vec![fault()]);
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(converted(&block)), "{block:?}");
    // A second assignment after the check is outside it.
    let mut block = range_checked_body(wide, -(1 << 31), (1 << 31) - 1, vec![fault()]);
    block.insert(
        3,
        Stmt::Assign {
            var: VarId(0),
            value: convert(expr::scalar_of("wide"), ScalarType::I64),
        },
    );
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(converted(&block)), "{block:?}");
}

/// A counter stepped under `x < n && other`, which the lowering writes as a
/// branch that otherwise assigns `false`, is bounded by the first test.
#[test]
fn a_counter_stepped_under_a_joined_test_is_proven() {
    let mut block = counted(i64_lit(4), Vec::new(), i64_lit(1));
    let Stmt::Loop { body } = block.last_mut().unwrap() else {
        panic!("a loop");
    };
    // v2 = v0 < v1; if v2 { v5 = other } else { v5 = false }; if v5 { ... }
    let Stmt::Let { value: test, .. } = body[0].clone() else {
        panic!("a test");
    };
    body.splice(
        0..2,
        [
            Stmt::Let {
                var: VarId(2),
                value: test,
            },
            Stmt::If {
                cond: var(2),
                then_block: vec![Stmt::Assign {
                    var: VarId(5),
                    value: expr::lit_bool(true),
                }],
                else_block: vec![Stmt::Assign {
                    var: VarId(5),
                    value: expr::lit_bool(false),
                }],
            },
        ],
    );
    let Some(Stmt::If { cond, .. }) = body.last_mut() else {
        panic!("a guarded block");
    };
    *cond = var(5);
    exact_int_to_f32(&mut block, &params());
    assert!(is_single_rounding(counter_conversion(&block)), "{block:?}");
}

#[test]
fn a_float_through_the_same_shape_is_left_alone() {
    // `convert<f32>(convert<f64>(x))` of an `f32` is not an integer conversion.
    let mut block = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::Assign {
            var: VarId(0),
            value: expr::lit_f32(1.5),
        },
        Stmt::Let {
            var: VarId(1),
            value: via_f64(var(0)),
        },
    ];
    exact_int_to_f32(&mut block, &params());
    assert!(!is_single_rounding(converted(&block)), "{block:?}");
}

/// The claim the rewrite rests on: through binary64 or straight, an integer of
/// at most 2^53 rounds to the same `f32`. The edges are the halfway cases.
#[test]
fn one_rounding_equals_two_for_every_integer_up_to_2_pow_53() {
    let mut cases: Vec<i64> = Vec::new();
    for shift in 24..=53_u32 {
        let base = 1_i64 << shift;
        for delta in -4..=4_i64 {
            cases.push(base + delta);
            cases.push(-(base + delta));
        }
        // Halfway between two `f32`s at this magnitude, and one off either way.
        if shift > 24 {
            let half = 1_i64 << (shift - 24);
            for delta in -2..=2_i64 {
                cases.push(base + half + delta);
                cases.push(base + 3 * half + delta);
            }
        }
    }
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    for _ in 0..200_000 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let magnitude = i64::try_from(seed >> 11).expect("53 bits");
        cases.push(if seed & 1 == 0 { magnitude } else { -magnitude });
    }
    for value in cases {
        if value.unsigned_abs() > 1 << 53 {
            continue;
        }
        assert_eq!((value as f64) as f32, value as f32, "{value}");
    }
}
