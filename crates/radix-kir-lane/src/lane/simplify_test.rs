//! The lane simplifier: a rebuilt coordinate is the lane, a proven check is
//! dropped, and a check no fact proves stays.

use super::*;
use crate::lane::LANE_WORKGROUP;
use radix_kir::build::expr;
use radix_kir::ir::FaultRecord;
use radix_kir::param::{Access, AlignFact};
use radix_kir::types::{AccessWidth, ElemType, Type};
use radix_kir::{FAULT_FATAL_ARITHMETIC, FAULT_FATAL_BOUNDS, Size};

fn lane() -> Expr {
    Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            Expr::Convert {
                value: Box::new(expr::group_x()),
                to: ScalarType::U64,
                policy: StorePolicy::Plain,
                rounding: radix_kir::ir::Rounding::NearestEven,
            },
            Expr::Convert {
                value: Box::new(expr::group_size_x()),
                to: ScalarType::U64,
                policy: StorePolicy::Plain,
                rounding: radix_kir::ir::Rounding::NearestEven,
            },
        ),
        Expr::Convert {
            value: Box::new(expr::thread_x()),
            to: ScalarType::U64,
            policy: StorePolicy::Plain,
            rounding: radix_kir::ir::Rounding::NearestEven,
        },
    )
}

fn int(value: i128) -> Expr {
    Expr::Const(Constant::Int {
        ty: ScalarType::I64,
        value,
    })
}

fn to_i64(value: Expr) -> Expr {
    Expr::Convert {
        value: Box::new(value),
        to: ScalarType::I64,
        policy: StorePolicy::Plain,
        rounding: radix_kir::ir::Rounding::NearestEven,
    }
}

fn params() -> Vec<Param> {
    vec![
        Param::buffer(
            "b0",
            ElemType::Value(Type::Scalar(ScalarType::F32)),
            Access::Read,
        ),
        Param::buffer(
            "b1",
            ElemType::Value(Type::Scalar(ScalarType::F32)),
            Access::Read,
        ),
        Param::buffer(
            "b2",
            ElemType::Value(Type::Scalar(ScalarType::F32)),
            Access::ReadWrite,
        ),
    ]
}

fn load(buffer: &str, index: Expr) -> Expr {
    Expr::load(
        Place::Buffer {
            param: buffer.to_owned(),
            index: Box::new(index),
        },
        AccessWidth::W1,
        AlignFact::Element,
    )
}

fn store(buffer: &str, index: Expr, value: Expr) -> Stmt {
    Stmt::Store {
        target: Place::Buffer {
            param: buffer.to_owned(),
            index: Box::new(index),
        },
        value,
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    }
}

#[test]
fn guarded_rounding_shadow_rewrites_nested_float_reads_and_keeps_faults() {
    let slot = VarId(30);
    let shadow = VarId(31);
    let input = Expr::f32(1.5);
    let floor = Expr::math(radix_kir::ir::MathFn::Floor, vec![input.clone()]);
    let body = vec![
        Stmt::Var {
            var: slot,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: shadow,
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::Assign {
            var: slot,
            value: Expr::Convert {
                value: Box::new(floor.clone()),
                to: ScalarType::I64,
                policy: StorePolicy::Saturating,
                rounding: radix_kir::ir::Rounding::TowardZero,
            },
        },
        Stmt::Assign {
            var: shadow,
            value: floor,
        },
        Stmt::If {
            cond: Expr::Var(VarId(32)),
            then_block: vec![Stmt::Fault(FaultRecord {
                code: FAULT_FATAL_ARITHMETIC,
                detail: None,
            })],
            else_block: Vec::new(),
        },
        Stmt::If {
            cond: Expr::Var(VarId(33)),
            then_block: vec![store(
                "b2",
                Expr::u32(0),
                Expr::Convert {
                    value: Box::new(Expr::Convert {
                        value: Box::new(Expr::Var(slot)),
                        to: ScalarType::F64,
                        policy: StorePolicy::Plain,
                        rounding: radix_kir::ir::Rounding::NearestEven,
                    }),
                    to: ScalarType::F32,
                    policy: StorePolicy::Plain,
                    rounding: radix_kir::ir::Rounding::NearestEven,
                },
            )],
            else_block: Vec::new(),
        },
    ];
    let rounded = HashMap::from([(slot, (shadow, ScalarType::F32))]);
    let result = simplify_with_rounded_reads(body, &params(), None, &rounded);
    let text = format!("{result:?}");
    assert!(text.contains("Fault"), "fault guard was dropped: {text}");
    assert!(
        text.contains("value: Var(VarId(31))"),
        "nested read was not folded: {text}"
    );
    assert!(
        !text.contains("to: I64"),
        "integer conversion remains: {text}"
    );
}

#[test]
fn rounding_shadow_requires_a_recorded_single_definition() {
    let slot = VarId(40);
    let shadow = VarId(41);
    let converted = || Expr::Convert {
        value: Box::new(Expr::Convert {
            value: Box::new(Expr::Var(slot)),
            to: ScalarType::F64,
            policy: StorePolicy::Plain,
            rounding: radix_kir::ir::Rounding::NearestEven,
        }),
        to: ScalarType::F32,
        policy: StorePolicy::Plain,
        rounding: radix_kir::ir::Rounding::NearestEven,
    };
    let body = vec![
        Stmt::Var {
            var: slot,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: shadow,
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::Assign {
            var: slot,
            value: Expr::f32(1.0),
        },
        Stmt::Assign {
            var: slot,
            value: Expr::f32(2.0),
        },
        store("b2", Expr::u32(0), converted()),
    ];
    let rounded = HashMap::from([(slot, (shadow, ScalarType::F32))]);
    let result = simplify_with_rounded_reads(body, &params(), None, &rounded);
    let text = format!("{result:?}");
    assert!(
        text.contains("to: F64"),
        "multi-write slot was folded: {text}"
    );
}

#[test]
fn an_unrecorded_saturating_conversion_is_not_folded() {
    let slot = VarId(50);
    let shadow = VarId(51);
    let body = vec![
        Stmt::Var {
            var: slot,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: shadow,
            ty: Type::Scalar(ScalarType::F32),
        },
        Stmt::Assign {
            var: slot,
            value: Expr::Convert {
                value: Box::new(Expr::f32(f64::NAN)),
                to: ScalarType::I64,
                policy: StorePolicy::Saturating,
                rounding: radix_kir::ir::Rounding::TowardZero,
            },
        },
        store(
            "b2",
            Expr::u32(0),
            Expr::Convert {
                value: Box::new(Expr::Var(slot)),
                to: ScalarType::F32,
                policy: StorePolicy::Plain,
                rounding: radix_kir::ir::Rounding::NearestEven,
            },
        ),
    ];
    let result = simplify_with_rounded_reads(body, &params(), None, &HashMap::new());
    let text = format!("{result:?}");
    assert!(
        text.contains("to: I64"),
        "unguarded saturation was removed: {text}"
    );
}

/// The shape the lowering writes for `o[[t, j]] <- a + b[[t, j]]`: the lane
/// split by `n`, rebuilt for the index, with a lane guard and the bound check.
fn add_rows(total: i128, n: i128) -> (Block, Vec<Param>, Launch) {
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: lane(),
        },
        Stmt::Let {
            var: VarId(1),
            value: int(total / n),
        },
        Stmt::Let {
            var: VarId(2),
            value: int(n),
        },
        Stmt::Let {
            var: VarId(3),
            value: Expr::arith(
                ArithOp::Mul,
                to_i64(Expr::Var(VarId(1))),
                to_i64(Expr::Var(VarId(2))),
            ),
        },
        Stmt::Let {
            var: VarId(4),
            value: Expr::Var(VarId(3)),
        },
        Stmt::Let {
            var: VarId(5),
            value: Expr::compare(CompareOp::Ge, Expr::Var(VarId(0)), Expr::Var(VarId(4))),
        },
        Stmt::If {
            cond: Expr::Var(VarId(5)),
            then_block: vec![Stmt::Return],
            else_block: vec![
                Stmt::Let {
                    var: VarId(7),
                    value: Expr::arith(
                        ArithOp::Rem,
                        to_i64(Expr::Var(VarId(0))),
                        Expr::Var(VarId(2)),
                    ),
                },
                Stmt::Let {
                    var: VarId(8),
                    value: Expr::Var(VarId(7)),
                },
                Stmt::Let {
                    var: VarId(9),
                    value: Expr::arith(
                        ArithOp::Div,
                        to_i64(Expr::Var(VarId(0))),
                        Expr::Var(VarId(2)),
                    ),
                },
                Stmt::Let {
                    var: VarId(10),
                    value: Expr::Var(VarId(9)),
                },
                Stmt::Let {
                    var: VarId(11),
                    value: Expr::Var(VarId(10)),
                },
                Stmt::Let {
                    var: VarId(12),
                    value: Expr::Var(VarId(8)),
                },
                Stmt::If {
                    cond: Expr::compare(CompareOp::Ge, Expr::Var(VarId(0)), int(total)),
                    then_block: vec![Stmt::Fault(FaultRecord {
                        code: FAULT_FATAL_BOUNDS,
                        detail: Some(Expr::Var(VarId(0))),
                    })],
                    else_block: Vec::new(),
                },
                Stmt::Let {
                    var: VarId(13),
                    value: load("b0", Expr::Var(VarId(0))),
                },
                Stmt::Let {
                    var: VarId(15),
                    value: int(n),
                },
                Stmt::Let {
                    var: VarId(17),
                    value: Expr::arith(ArithOp::Mul, Expr::Var(VarId(11)), Expr::Var(VarId(15))),
                },
                Stmt::Let {
                    var: VarId(18),
                    value: Expr::arith(ArithOp::Add, Expr::Var(VarId(17)), Expr::Var(VarId(12))),
                },
                Stmt::Let {
                    var: VarId(19),
                    value: Expr::Var(VarId(18)),
                },
                Stmt::Let {
                    var: VarId(25),
                    value: load("b1", Expr::Var(VarId(19))),
                },
                store(
                    "b2",
                    Expr::Var(VarId(19)),
                    Expr::arith(ArithOp::Add, Expr::Var(VarId(13)), Expr::Var(VarId(25))),
                ),
            ],
        },
    ];
    let launch = Launch::linear(
        Size::lit(LANE_WORKGROUP),
        Size::lit(u64::try_from(total).unwrap()).div_ceil(Size::lit(LANE_WORKGROUP)),
    );
    (body, params(), launch)
}

fn any(block: &Block, predicate: &dyn Fn(&Stmt) -> bool) -> bool {
    block.iter().any(|stmt| match stmt {
        Stmt::If {
            then_block,
            else_block,
            ..
        } => any(then_block, predicate) || any(else_block, predicate),
        Stmt::For { body, .. } | Stmt::Loop { body } => any(body, predicate),
        other => predicate(other),
    })
}

fn any_expr(expr: &Expr, predicate: &dyn Fn(&Expr) -> bool) -> bool {
    predicate(expr)
        || expr
            .children()
            .into_iter()
            .any(|child| any_expr(child, predicate))
}

fn has_div(block: &Block) -> bool {
    let is_div = |expr: &Expr| matches!(expr, Expr::Arith(ArithOp::Div | ArithOp::Rem, ..));
    block.iter().any(|stmt| match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => any_expr(value, &is_div),
        Stmt::Store { target, value, .. } => {
            any_expr(target.index(), &is_div) || any_expr(value, &is_div)
        }
        Stmt::If {
            cond,
            then_block,
            else_block,
        } => any_expr(cond, &is_div) || has_div(then_block) || has_div(else_block),
        Stmt::For { from, to, body, .. } => {
            any_expr(from, &is_div) || any_expr(to, &is_div) || has_div(body)
        }
        Stmt::Loop { body } => has_div(body),
        Stmt::Fault(record) => record
            .detail
            .as_ref()
            .is_some_and(|detail| any_expr(detail, &is_div)),
        _ => false,
    })
}

fn has_fault(block: &Block) -> bool {
    any(block, &|stmt| matches!(stmt, Stmt::Fault(_)))
}

#[test]
fn a_lane_read_and_write_at_its_coordinates_has_no_division_or_fault() {
    let (body, params, launch) = add_rows(61440, 960);
    let body = simplify(body, &params, Some(&launch));
    assert!(!has_div(&body), "{body:#?}");
    assert!(!has_fault(&body), "{body:#?}");
}

#[test]
fn a_u8_fill_over_two_billion_lanes_needs_no_fault_record() {
    let total = 2_200_000_000_i128;
    let (body, params, launch) = add_rows(total, 320);
    let body = simplify(body, &params, Some(&launch));
    assert!(!has_div(&body), "{body:#?}");
    assert!(!has_fault(&body), "{body:#?}");
    assert!(launch.check_literal_fault_lanes().is_ok());
}

#[test]
fn a_runtime_extent_still_needs_no_division_for_a_rebuilt_coordinate() {
    let count = Expr::arith(
        ArithOp::Mul,
        to_i64(expr::extent_of("b2", 0)),
        to_i64(expr::extent_of("b2", 1)),
    );
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: lane(),
        },
        Stmt::Let {
            var: VarId(4),
            value: count.clone(),
        },
        Stmt::Let {
            var: VarId(5),
            value: Expr::compare(CompareOp::Ge, Expr::Var(VarId(0)), Expr::Var(VarId(4))),
        },
        Stmt::If {
            cond: Expr::Var(VarId(5)),
            then_block: vec![Stmt::Return],
            else_block: vec![
                Stmt::Let {
                    var: VarId(7),
                    value: Expr::arith(
                        ArithOp::Rem,
                        to_i64(Expr::Var(VarId(0))),
                        to_i64(expr::extent_of("b2", 1)),
                    ),
                },
                Stmt::Let {
                    var: VarId(9),
                    value: Expr::arith(
                        ArithOp::Div,
                        to_i64(Expr::Var(VarId(0))),
                        to_i64(expr::extent_of("b2", 1)),
                    ),
                },
                Stmt::If {
                    cond: Expr::compare(CompareOp::Ge, Expr::Var(VarId(0)), count),
                    then_block: vec![Stmt::Fault(FaultRecord {
                        code: FAULT_FATAL_BOUNDS,
                        detail: Some(Expr::Var(VarId(0))),
                    })],
                    else_block: Vec::new(),
                },
                Stmt::Let {
                    var: VarId(17),
                    value: Expr::arith(
                        ArithOp::Mul,
                        Expr::Var(VarId(9)),
                        to_i64(expr::extent_of("b2", 1)),
                    ),
                },
                Stmt::Let {
                    var: VarId(18),
                    value: Expr::arith(ArithOp::Add, Expr::Var(VarId(17)), Expr::Var(VarId(7))),
                },
                Stmt::Let {
                    var: VarId(19),
                    value: Expr::Var(VarId(18)),
                },
                store("b2", Expr::Var(VarId(19)), load("b0", Expr::Var(VarId(0)))),
            ],
        },
    ];
    let mut params = params();
    params.push(Param::extent("b2", 0));
    params.push(Param::extent("b2", 1));
    let launch = Launch::linear(
        Size::lit(LANE_WORKGROUP),
        Size::extent("b2", 0)
            .times(Size::extent("b2", 1))
            .div_ceil(Size::lit(LANE_WORKGROUP)),
    );
    let body = simplify(body, &params, Some(&launch));
    assert!(!has_div(&body), "{body:#?}");
    assert!(!has_fault(&body), "{body:#?}");
}

#[test]
fn a_neighbour_row_read_rebuilds_its_offset_coordinate_without_division() {
    // A stencil read of the row below or above a lane re-derives the row and
    // the column from the flat lane index, then adds the constant row offset
    // back: `(x / y + k) * y + x % y`. That is `x + k * y`, which the signed
    // word carries without a wide carrier.
    for (offset, mirrored) in [(1, false), (1, true), (-1, false), (2, false)] {
        let width = to_i64(expr::extent_of("b2", 1));
        let flat = to_i64(Expr::Var(VarId(0)));
        let quotient = Expr::arith(ArithOp::Div, flat.clone(), width.clone());
        let row = if mirrored {
            Expr::arith(ArithOp::Add, int(offset), quotient)
        } else {
            Expr::arith(ArithOp::Add, quotient, int(offset))
        };
        let body = vec![
            Stmt::Let {
                var: VarId(0),
                value: lane(),
            },
            Stmt::Let {
                var: VarId(7),
                value: Expr::arith(ArithOp::Rem, flat, width.clone()),
            },
            Stmt::Let {
                var: VarId(10),
                value: row,
            },
            Stmt::Let {
                var: VarId(17),
                value: Expr::arith(ArithOp::Mul, Expr::Var(VarId(10)), width.clone()),
            },
            Stmt::Let {
                var: VarId(18),
                value: Expr::arith(ArithOp::Add, Expr::Var(VarId(17)), Expr::Var(VarId(7))),
            },
            Stmt::Let {
                var: VarId(19),
                value: Expr::Var(VarId(18)),
            },
            store("b2", Expr::Var(VarId(19)), load("b0", Expr::Var(VarId(0)))),
        ];
        let mut params = params();
        params.push(Param::extent("b2", 0));
        params.push(Param::extent("b2", 1));
        let launch = Launch::linear(
            Size::lit(LANE_WORKGROUP),
            Size::extent("b2", 0)
                .times(Size::extent("b2", 1))
                .div_ceil(Size::lit(LANE_WORKGROUP)),
        );
        let body = simplify(body, &params, Some(&launch));
        // The quotient, the remainder and the row scaling all fold into the
        // flat index plus the offset rows; without the offset rule the
        // division, the remainder and the bounds fault all remain.
        assert!(!has_div(&body), "offset {offset}: {body:#?}");
        assert!(!has_fault(&body), "offset {offset}: {body:#?}");
    }
}

#[test]
fn a_division_by_an_unproven_scalar_keeps_its_check() {
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: lane(),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Eq, expr::scalar_of("d"), int(0)),
            then_block: vec![Stmt::Fault(FaultRecord {
                code: FAULT_FATAL_ARITHMETIC,
                detail: None,
            })],
            else_block: Vec::new(),
        },
        Stmt::Let {
            var: VarId(1),
            value: Expr::arith(
                ArithOp::Div,
                to_i64(Expr::Var(VarId(0))),
                expr::scalar_of("d"),
            ),
        },
        store("b2", int(0), Expr::Var(VarId(1))),
    ];
    let mut params = params();
    params.push(Param::Scalar {
        name: "d".to_owned(),
        ty: Type::Scalar(ScalarType::I64),
    });
    let launch = Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(1));
    let body = simplify(body, &params, Some(&launch));
    assert!(has_div(&body), "{body:#?}");
    assert!(has_fault(&body), "{body:#?}");
}

#[test]
fn a_remaining_coordinate_division_divides_in_thirty_two_unsigned_bits() {
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: lane(),
        },
        Stmt::Let {
            var: VarId(1),
            value: Expr::arith(
                ArithOp::Div,
                to_i64(Expr::Var(VarId(0))),
                to_i64(expr::extent_of("b2", 1)),
            ),
        },
        store("b2", Expr::Var(VarId(1)), int(0)),
    ];
    let mut params = params();
    params.push(Param::extent("b2", 1));
    let launch = Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(1));
    let body = simplify(body, &params, Some(&launch));
    assert!(!has_fault(&body), "{body:#?}");
    let narrow = any(&body, &|stmt| match stmt {
        Stmt::Let { value, .. } | Stmt::Assign { value, .. } => any_expr(value, &|expr| {
            matches!(
                expr,
                Expr::Arith(
                    ArithOp::Div,
                    a,
                    b
                ) if matches!(a.as_ref(), Expr::Convert { to: ScalarType::U32, .. })
                    && matches!(b.as_ref(), Expr::Convert { to: ScalarType::U32, .. })
            )
        }),
        _ => false,
    });
    assert!(narrow, "{body:#?}");
}

/// The shape of a run-time shaped tensor fill: the lane guard and the bounds
/// check state the same product, but the lowering widens its factors on
/// different sides of the multiply, so neither condition is structurally the
/// same expression.
fn runtime_fill(widened_factor: bool) -> (Block, Vec<Param>, Launch) {
    let extent = |axis: u8| to_i64(expr::extent_of("b2", axis));
    let widen = |value: Expr| Expr::Convert {
        value: Box::new(value),
        to: ScalarType::U64,
        policy: StorePolicy::Plain,
        rounding: radix_kir::ir::Rounding::NearestEven,
    };
    // The guard widens one factor before the multiply; the bounds check widens
    // the whole product. Both state the same bound.
    let guard_bound = if widened_factor {
        widen(Expr::arith(ArithOp::Mul, extent(0), widen(extent(1))))
    } else {
        widen(Expr::arith(ArithOp::Mul, extent(0), extent(1)))
    };
    let fault_bound = widen(Expr::arith(ArithOp::Mul, extent(0), extent(1)));
    let guard = Expr::compare(CompareOp::Ge, Expr::Var(VarId(0)), guard_bound);
    let fault = Expr::compare(CompareOp::Ge, Expr::Var(VarId(0)), fault_bound);
    let body = vec![
        Stmt::Let {
            var: VarId(0),
            value: lane(),
        },
        Stmt::If {
            cond: guard,
            then_block: vec![Stmt::Return],
            else_block: vec![
                Stmt::If {
                    cond: fault,
                    then_block: vec![Stmt::Fault(FaultRecord {
                        code: FAULT_FATAL_BOUNDS,
                        detail: Some(Expr::Var(VarId(0))),
                    })],
                    else_block: Vec::new(),
                },
                store("b2", Expr::Var(VarId(0)), int(0)),
            ],
        },
    ];
    let mut params = params();
    params.push(Param::extent("b2", 0));
    params.push(Param::extent("b2", 1));
    let launch = Launch::linear(
        Size::lit(LANE_WORKGROUP),
        Size::extent("b2", 0)
            .times(Size::extent("b2", 1))
            .div_ceil(Size::lit(LANE_WORKGROUP)),
    );
    (body, params, launch)
}

#[test]
fn a_guard_and_its_check_match_across_widened_factors() {
    let (body, params, launch) = runtime_fill(true);
    let body = simplify(body, &params, Some(&launch));
    assert!(!has_fault(&body), "{body:#?}");
}

#[test]
fn a_guard_and_its_check_match_across_an_integer_literal_width() {
    let mut facts = Facts::standalone();
    let left = Expr::compare(CompareOp::Ge, Expr::Var(VarId(0)), int(20));
    let right = Expr::compare(
        CompareOp::Ge,
        Expr::Var(VarId(0)),
        Expr::Const(Constant::Int {
            ty: ScalarType::U64,
            value: 20,
        }),
    );
    assert!(same_condition(&left, &right, &mut facts));
}

/// A store whose value is proven inside its cell's range cannot fault, so it
/// carries no fault record; one whose value may not fit keeps the check.
fn u8_store(value: i128) -> (Block, Vec<Param>, Launch) {
    let body = vec![Stmt::Store {
        target: Place::Buffer {
            param: "b2".to_owned(),
            index: Box::new(int(0)),
        },
        value: Expr::Const(Constant::Int {
            ty: ScalarType::I64,
            value,
        }),
        width: AccessWidth::W1,
        policy: StorePolicy::Trapping,
        align: radix_kir::AlignFact::Element,
    }];
    let params = vec![Param::buffer(
        "b2",
        ElemType::Value(Type::Scalar(ScalarType::U8)),
        Access::ReadWrite,
    )];
    (
        body,
        params,
        Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(1)),
    )
}

fn traps(block: &Block) -> bool {
    any(block, &|stmt| {
        matches!(
            stmt,
            Stmt::Store {
                policy: StorePolicy::Trapping,
                ..
            }
        )
    })
}

#[test]
fn a_trapping_store_whose_value_fits_is_plain() {
    let (body, params, launch) = u8_store(7);
    let body = simplify(body, &params, Some(&launch));
    assert!(!traps(&body), "{body:#?}");
}

#[test]
fn a_trapping_store_whose_value_may_not_fit_keeps_its_check() {
    let (body, params, launch) = u8_store(300);
    let body = simplify(body, &params, Some(&launch));
    assert!(traps(&body), "{body:#?}");
}

#[test]
fn a_write_between_a_guard_and_a_check_keeps_the_check() {
    let condition = Expr::compare(CompareOp::Ge, Expr::Var(VarId(0)), int(5));
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: VarId(0),
            value: int(0),
        },
        Stmt::If {
            cond: condition.clone(),
            then_block: Vec::new(),
            else_block: vec![
                Stmt::Assign {
                    var: VarId(0),
                    value: int(10),
                },
                Stmt::If {
                    cond: condition,
                    then_block: vec![Stmt::Fault(FaultRecord {
                        code: FAULT_FATAL_ARITHMETIC,
                        detail: None,
                    })],
                    else_block: Vec::new(),
                },
            ],
        },
    ];
    let launch = Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(1));
    let body = simplify(body, &params(), Some(&launch));
    assert!(has_fault(&body), "{body:#?}");
}

/// A condition no fact proves, so both arms survive pruning untouched.
fn runtime_condition() -> (Expr, Stmt, Stmt) {
    let value = to_i64(load("b0", int(0)));
    let declare = Stmt::Var {
        var: VarId(0),
        ty: Type::Scalar(ScalarType::I64),
    };
    let assign = Stmt::Assign {
        var: VarId(0),
        value,
    };
    let cond = Expr::compare(CompareOp::Ge, Expr::Var(VarId(0)), int(5));
    (cond, declare, assign)
}

#[test]
fn an_if_whose_then_arm_prunes_empty_keeps_its_else_guarded() {
    // A branch with an empty then arm and a guarded else arm is not a no-op:
    // the else arm must stay behind the condition, not run on every lane.
    let (cond, declare, assign) = runtime_condition();
    let body = vec![
        declare,
        assign,
        Stmt::If {
            cond,
            then_block: Vec::new(),
            else_block: vec![store("b2", int(0), int(7))],
        },
    ];
    let launch = Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(1));
    let body = simplify(body, &params(), Some(&launch));
    // The store lives only inside the guarded arm: no store leaked to the top
    // level, and the branch itself survived.
    assert!(
        !body.iter().any(|stmt| matches!(stmt, Stmt::Store { .. })),
        "{body:#?}"
    );
    let guarded =
        matches!(body.last(), Some(Stmt::If { else_block, .. }) if !else_block.is_empty());
    assert!(guarded, "{body:#?}");
}

#[test]
fn an_if_whose_arms_both_prune_empty_leaves_nothing() {
    // Neither arm writes or faults, and the condition's operands are pure, so
    // the whole branch drops.
    let (cond, declare, assign) = runtime_condition();
    let body = vec![
        declare,
        assign,
        Stmt::If {
            cond,
            then_block: Vec::new(),
            else_block: Vec::new(),
        },
    ];
    let launch = Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(1));
    let body = simplify(body, &params(), Some(&launch));
    assert!(body.is_empty(), "{body:#?}");
}

#[test]
fn ranged_trapping_store_and_convert_relax_only_when_proven_within_bounds() {
    use radix_kir::ir::RangeStorePolicy;

    let ranged = StorePolicy::Ranged {
        policy: RangeStorePolicy::Trapping,
        lo: 0,
        hi: 7,
    };
    let params = vec![Param::buffer(
        "out",
        ElemType::Value(Type::Scalar(ScalarType::I32)),
        Access::ReadWrite,
    )];
    let body = vec![
        Stmt::Store {
            target: Place::Buffer {
                param: "out".to_owned(),
                index: Box::new(Expr::u32(0)),
            },
            value: int(5),
            width: AccessWidth::W1,
            policy: ranged,
            align: radix_kir::AlignFact::Element,
        },
        Stmt::Store {
            target: Place::Buffer {
                param: "out".to_owned(),
                index: Box::new(Expr::u32(1)),
            },
            value: int(10),
            width: AccessWidth::W1,
            policy: ranged,
            align: radix_kir::AlignFact::Element,
        },
        Stmt::Store {
            target: Place::Buffer {
                param: "out".to_owned(),
                index: Box::new(Expr::u32(2)),
            },
            value: Expr::Convert {
                value: Box::new(int(5)),
                to: ScalarType::I32,
                policy: ranged,
                rounding: radix_kir::ir::Rounding::NearestEven,
            },
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
        Stmt::Store {
            target: Place::Buffer {
                param: "out".to_owned(),
                index: Box::new(Expr::u32(3)),
            },
            value: Expr::Convert {
                value: Box::new(int(10)),
                to: ScalarType::I32,
                policy: ranged,
                rounding: radix_kir::ir::Rounding::NearestEven,
            },
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
    ];
    let launch = Launch::linear(Size::lit(LANE_WORKGROUP), Size::lit(1));
    let body = simplify(body, &params, Some(&launch));

    let policies: Vec<_> = body
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::Store { value, policy, .. } => Some((value, *policy)),
            _ => None,
        })
        .collect();
    assert_eq!(policies.len(), 4, "{body:#?}");
    assert_eq!(policies[0].1, StorePolicy::Plain);
    assert_eq!(policies[1].1, ranged);
    assert!(matches!(
        policies[2].0,
        Expr::Convert {
            policy: StorePolicy::Plain,
            ..
        }
    ));
    assert!(matches!(
        policies[3].0,
        Expr::Convert { policy, .. } if *policy == ranged
    ));
}

#[test]
fn single_assign_temp_results_promote_to_let() {
    let body = vec![
        Stmt::Var {
            var: VarId(1),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Let {
            var: VarId(0),
            value: Expr::arith(ArithOp::Add, load("b0", int(0)), int(1)),
        },
        Stmt::Assign {
            var: VarId(1),
            value: Expr::Var(VarId(0)),
        },
        Stmt::Let {
            var: VarId(2),
            value: Expr::arith(ArithOp::Div, Expr::Var(VarId(1)), int(2)),
        },
        store("b2", int(0), Expr::Var(VarId(2))),
    ];
    let temps = HashMap::from([(VarId(1), VarId(0))]);
    let promoted = promote_single_assign_temps(body, &temps);
    assert!(
        !promoted
            .iter()
            .any(|stmt| matches!(stmt, Stmt::Var { var, .. } if *var == VarId(1))),
        "{promoted:#?}"
    );
    assert!(
        promoted
            .iter()
            .any(|stmt| matches!(stmt, Stmt::Let { var, .. } if *var == VarId(1))),
        "{promoted:#?}"
    );
}

#[test]
fn constant_float_and_int_to_float_conversions_fold() {
    let f64_zero = Expr::Const(Constant::Float {
        ty: ScalarType::F64,
        value: 0.0,
    });
    let f64_neg_zero = Expr::Const(Constant::Float {
        ty: ScalarType::F64,
        value: -0.0,
    });
    let f64_midpoint = Expr::Const(Constant::Float {
        ty: ScalarType::F64,
        value: 1.0 + f64::from(f32::EPSILON) * 0.500_001,
    });
    let f64_overflow = Expr::Const(Constant::Float {
        ty: ScalarType::F64,
        value: 1.0e300,
    });
    let int_zero_via_f64 = Expr::Convert {
        value: Box::new(Expr::Convert {
            value: Box::new(int(0)),
            to: ScalarType::F64,
            policy: StorePolicy::Plain,
            rounding: Rounding::NearestEven,
        }),
        to: ScalarType::F32,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    };
    let body = vec![
        store(
            "b2",
            Expr::u32(0),
            Expr::Convert {
                value: Box::new(f64_zero),
                to: ScalarType::F32,
                policy: StorePolicy::Plain,
                rounding: Rounding::NearestEven,
            },
        ),
        store(
            "b2",
            Expr::u32(1),
            Expr::Convert {
                value: Box::new(f64_neg_zero),
                to: ScalarType::F32,
                policy: StorePolicy::Plain,
                rounding: Rounding::NearestEven,
            },
        ),
        store(
            "b2",
            Expr::u32(2),
            Expr::Convert {
                value: Box::new(f64_midpoint),
                to: ScalarType::F32,
                policy: StorePolicy::Plain,
                rounding: Rounding::TowardZero,
            },
        ),
        store(
            "b2",
            Expr::u32(3),
            Expr::Convert {
                value: Box::new(f64_overflow.clone()),
                to: ScalarType::F32,
                policy: StorePolicy::Trapping,
                rounding: Rounding::NearestEven,
            },
        ),
        store("b2", Expr::u32(4), int_zero_via_f64),
        store(
            "b2",
            Expr::u32(5),
            Expr::Convert {
                value: Box::new(f64_overflow),
                to: ScalarType::F32,
                policy: StorePolicy::Plain,
                rounding: Rounding::NearestEven,
            },
        ),
    ];
    let simplified = simplify(body, &params(), None);
    let values: Vec<_> = simplified
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::Store { value, .. } => Some(value),
            _ => None,
        })
        .collect();
    assert_eq!(values.len(), 6);
    assert_eq!(
        values[0],
        &Expr::Const(Constant::Float {
            ty: ScalarType::F32,
            value: 0.0,
        })
    );
    assert!(matches!(
        values[1],
        Expr::Const(Constant::Float {
            ty: ScalarType::F32,
            value,
        }) if value.to_bits() == (-0.0_f64).to_bits()
    ));
    assert_eq!(
        values[2],
        &Expr::Const(Constant::Float {
            ty: ScalarType::F32,
            value: 1.0,
        })
    );
    assert!(matches!(
        values[3],
        Expr::Convert {
            to: ScalarType::F32,
            policy: StorePolicy::Trapping,
            ..
        }
    ));
    assert_eq!(
        values[4],
        &Expr::Const(Constant::Float {
            ty: ScalarType::F32,
            value: 0.0,
        })
    );
    assert_eq!(
        values[5],
        &Expr::Const(Constant::Float {
            ty: ScalarType::F32,
            value: f64::INFINITY,
        })
    );
}

#[test]
fn unary_neg_float_constant_folds_before_narrowing() {
    let body = vec![store(
        "b2",
        Expr::u32(0),
        Expr::Convert {
            value: Box::new(Expr::Unary(
                UnaryOp::Neg,
                Box::new(Expr::Const(Constant::Float {
                    ty: ScalarType::F64,
                    value: 2.5,
                })),
            )),
            to: ScalarType::F32,
            policy: StorePolicy::Plain,
            rounding: Rounding::NearestEven,
        },
    )];
    let simplified = simplify(body, &params(), None);
    assert_eq!(
        simplified,
        vec![store(
            "b2",
            Expr::u32(0),
            Expr::Const(Constant::Float {
                ty: ScalarType::F32,
                value: -2.5,
            }),
        )]
    );
}

#[test]
fn narrowing_div_and_rem_inside_select_preserves_arm_types_and_bounds() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{Feature, KernelTier, Target, capability, validate};

    let lane_u64 = VarId(0);
    let lane_i64 = VarId(1);
    let cols = VarId(2);
    let rows = VarId(3);
    let row = VarId(4);
    let col = VarId(5);
    let clamped_neg_row = VarId(6);
    let clamped_pos_row = VarId(7);
    let clamped_col = VarId(8);
    let a = VarId(9);
    let b = VarId(10);

    let ext0 = Expr::ExtentOf {
        buffer: "b0".into(),
        axis: 0,
    };
    let ext1 = Expr::ExtentOf {
        buffer: "b0".into(),
        axis: 1,
    };
    let limit = Expr::arith(
        ArithOp::Mul,
        Expr::Convert {
            value: Box::new(ext0.clone()),
            to: ScalarType::U64,
            policy: StorePolicy::Plain,
            rounding: Rounding::NearestEven,
        },
        Expr::Convert {
            value: Box::new(ext1.clone()),
            to: ScalarType::U64,
            policy: StorePolicy::Plain,
            rounding: Rounding::NearestEven,
        },
    );

    let row_expr = Expr::arith(ArithOp::Div, Expr::Var(lane_i64), Expr::Var(cols));
    let col_expr = Expr::arith(ArithOp::Rem, Expr::Var(lane_i64), Expr::Var(cols));
    let row_plus_one = Expr::arith(ArithOp::Add, Expr::Var(row), int(1));
    let last_row = Expr::arith(ArithOp::Sub, Expr::Var(rows), int(1));

    let body = vec![
        Stmt::Let {
            var: lane_u64,
            value: lane(),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Ge, Expr::Var(lane_u64), limit),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        },
        Stmt::Let {
            var: lane_i64,
            value: to_i64(Expr::Var(lane_u64)),
        },
        Stmt::Let {
            var: rows,
            value: to_i64(ext0),
        },
        Stmt::Let {
            var: cols,
            value: to_i64(ext1),
        },
        Stmt::Let {
            var: row,
            value: row_expr,
        },
        Stmt::Let {
            var: col,
            value: col_expr,
        },
        Stmt::Let {
            var: clamped_neg_row,
            value: Expr::arith(
                ArithOp::Sub,
                Expr::Select {
                    cond: Box::new(Expr::compare(CompareOp::Gt, int(2), Expr::Var(row))),
                    then: Box::new(int(2)),
                    otherwise: Box::new(Expr::Var(row)),
                },
                int(2),
            ),
        },
        Stmt::Let {
            var: clamped_pos_row,
            value: Expr::Select {
                cond: Box::new(Expr::compare(
                    CompareOp::Lt,
                    last_row.clone(),
                    row_plus_one.clone(),
                )),
                then: Box::new(last_row),
                otherwise: Box::new(row_plus_one),
            },
        },
        Stmt::Let {
            var: clamped_col,
            value: Expr::arith(
                ArithOp::Sub,
                Expr::Select {
                    cond: Box::new(Expr::compare(CompareOp::Gt, int(2), Expr::Var(col))),
                    then: Box::new(int(2)),
                    otherwise: Box::new(Expr::Var(col)),
                },
                int(2),
            ),
        },
        Stmt::Let {
            var: a,
            value: load(
                "b0",
                Expr::arith(
                    ArithOp::Add,
                    Expr::arith(ArithOp::Mul, Expr::Var(clamped_neg_row), Expr::Var(cols)),
                    Expr::Var(clamped_col),
                ),
            ),
        },
        Stmt::Let {
            var: b,
            value: load(
                "b0",
                Expr::arith(
                    ArithOp::Add,
                    Expr::arith(ArithOp::Mul, Expr::Var(clamped_pos_row), Expr::Var(cols)),
                    Expr::Var(col),
                ),
            ),
        },
        store(
            "b2",
            Expr::Var(lane_i64),
            Expr::arith(ArithOp::Add, Expr::Var(a), Expr::Var(b)),
        ),
        Stmt::Return,
    ];

    let launch = Launch::linear(
        Size::Mul(
            Box::new(Size::extent("b0", 0)),
            Box::new(Size::extent("b0", 1)),
        ),
        Size::lit(LANE_WORKGROUP),
    );
    let simplified = simplify(body, &params(), Some(&launch));
    let debug = format!("{simplified:#?}");
    assert!(
        debug.contains("Div") && debug.contains("Rem") && debug.contains("to: U32"),
        "division and remainder should still narrow to u32: {debug}"
    );

    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let mut kernel = KernelBuilder::new("stencil-select-narrow");
        for param in params() {
            kernel.param(param);
        }
        kernel.param(Param::Extent {
            buffer: "b0".into(),
            axis: 0,
        });
        kernel.param(Param::Extent {
            buffer: "b0".into(),
            axis: 1,
        });
        for stmt in simplified.clone() {
            kernel.push(stmt);
        }
        let mut builder =
            ProgramBuilder::new("stencil-select-narrow", &target, KernelTier::Default);
        builder.stage(kernel.finish(), launch.clone());
        let program = builder.build();
        let validation = validate::validate(&program, &target);
        assert!(
            validation.is_ok(),
            "narrowed select program must validate on {:?}: {validation:?}",
            target.kind
        );
        let wide: Vec<_> = capability::required(&program)
            .into_iter()
            .filter(|req| req.feature == Feature::WideIntegerCarrier)
            .collect();
        assert!(
            wide.is_empty(),
            "clamped shift indexing should not require a wide carrier on {:?}: {wide:?}\n{debug}",
            target.kind
        );
    }
}

#[test]
fn redundant_plain_convert_keeps_inner_target_type() {
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::{KernelTier, Target, validate};

    let idx = VarId(0);
    let double_i64 = to_i64(to_i64(lane()));
    let body = vec![
        Stmt::Let {
            var: idx,
            value: Expr::arith(ArithOp::WrapMul, double_i64, int(4)),
        },
        store("b2", Expr::Var(idx), load("b0", Expr::u32(0))),
        Stmt::Return,
    ];
    let launch = Launch::linear(Size::lit(64), Size::lit(LANE_WORKGROUP));
    let simplified = simplify(body, &params(), Some(&launch));

    let mut kernel = KernelBuilder::new("redundant-plain-convert");
    for param in params() {
        kernel.param(param);
    }
    for stmt in simplified {
        kernel.push(stmt);
    }
    let target = Target::metal();
    let mut builder = ProgramBuilder::new("redundant-plain-convert", &target, KernelTier::Default);
    builder.stage(kernel.finish(), launch);
    let program = builder.build();
    let validation = validate::validate(&program, &target);
    assert!(
        validation.is_ok(),
        "collapsing convert<i64>(convert<i64>(u64)) must preserve i64: {validation:?}"
    );
}

#[test]
fn flow_assign_and_let_alias_prune_constant_step_branch() {
    let counter = VarId(0);
    let cond = VarId(1);
    let step = VarId(2);
    let body = vec![
        Stmt::Var {
            var: counter,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: step,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: counter,
            value: int(0),
        },
        Stmt::Let {
            var: cond,
            value: Expr::compare(CompareOp::Le, Expr::Var(counter), int(3)),
        },
        Stmt::If {
            cond: Expr::Var(cond),
            then_block: vec![Stmt::Assign {
                var: step,
                value: int(1),
            }],
            else_block: vec![Stmt::Assign {
                var: step,
                value: int(-1),
            }],
        },
        store(
            "b2",
            Expr::arith(ArithOp::Add, Expr::Var(counter), Expr::Var(step)),
            load("b0", Expr::u32(0)),
        ),
    ];
    let simplified = simplify(body, &params(), None);
    let has_if = simplified
        .iter()
        .any(|stmt| matches!(stmt, Stmt::If { .. }));
    assert!(
        !has_if,
        "constant branch through flow-assigned var and let alias should prune: {simplified:#?}"
    );
}

#[test]
fn reassigned_dependency_invalidates_boolean_let_alias_in_prune() {
    let x = VarId(0);
    let cond = VarId(1);
    let alias = VarId(2);
    let body = vec![
        Stmt::Var {
            var: x,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: x,
            value: int(0),
        },
        Stmt::Let {
            var: cond,
            value: Expr::compare(CompareOp::Eq, Expr::Var(x), int(0)),
        },
        Stmt::Let {
            var: alias,
            value: Expr::Var(cond),
        },
        Stmt::Assign {
            var: x,
            value: int(1),
        },
        Stmt::If {
            cond: Expr::Var(alias),
            then_block: vec![store(
                "b2",
                Expr::u32(0),
                Expr::Const(Constant::Float {
                    ty: ScalarType::F32,
                    value: 1.0,
                }),
            )],
            else_block: vec![store(
                "b2",
                Expr::u32(0),
                Expr::Const(Constant::Float {
                    ty: ScalarType::F32,
                    value: 2.0,
                }),
            )],
        },
    ];
    let simplified = simplify(body, &params(), None);
    let debug = format!("{simplified:#?}");
    assert!(
        debug.contains("value: 1.0") && !debug.contains("value: 2.0"),
        "boolean let alias captured when x == 0 must stay true after x = 1: {debug}"
    );

    // When x is unknown at the `let` definition, reassigning x = 1 later must
    // NOT allow `if alias` to fold to false.
    let unknown_params = vec![
        Param::Scalar {
            name: "s0".into(),
            ty: Type::Scalar(ScalarType::I64),
        },
        Param::buffer(
            "b2",
            ElemType::Value(Type::Scalar(ScalarType::F32)),
            Access::ReadWrite,
        ),
    ];
    let unknown_body = vec![
        Stmt::Var {
            var: x,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: x,
            value: Expr::ScalarOf("s0".into()),
        },
        Stmt::Let {
            var: cond,
            value: Expr::compare(CompareOp::Eq, Expr::Var(x), int(0)),
        },
        Stmt::Let {
            var: alias,
            value: Expr::Var(cond),
        },
        Stmt::Assign {
            var: x,
            value: int(1),
        },
        Stmt::If {
            cond: Expr::Var(alias),
            then_block: vec![store(
                "b2",
                Expr::u32(0),
                Expr::Const(Constant::Float {
                    ty: ScalarType::F32,
                    value: 1.0,
                }),
            )],
            else_block: vec![store(
                "b2",
                Expr::u32(0),
                Expr::Const(Constant::Float {
                    ty: ScalarType::F32,
                    value: 2.0,
                }),
            )],
        },
    ];
    let unknown_simplified = simplify(unknown_body, &unknown_params, None);
    let unknown_debug = format!("{unknown_simplified:#?}");
    assert!(
        unknown_debug.contains("value: 1.0") && unknown_debug.contains("value: 2.0"),
        "reassigning x = 1 after `let cond = (x == 0)` on unknown x must keep both arms: {unknown_debug}"
    );
}

#[test]
fn narrowing_skips_div_and_rem_when_original_scalar_type_is_unknown() {
    let a = VarId(0);
    let b = VarId(1);
    let selected = VarId(2);
    let shared_load = |index: u32| {
        Expr::load(
            Place::Shared {
                array: "s0".into(),
                index: Box::new(Expr::u32(index)),
            },
            AccessWidth::W1,
            AlignFact::Element,
        )
    };
    let body = vec![
        Stmt::Let {
            var: a,
            value: shared_load(0),
        },
        Stmt::Let {
            var: b,
            value: shared_load(1),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Lt, Expr::Var(a), int(0)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Gt, Expr::Var(a), int(16)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Lt, Expr::Var(b), int(1)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Gt, Expr::Var(b), int(16)),
            then_block: vec![Stmt::Return],
            else_block: Vec::new(),
        },
        Stmt::Let {
            var: selected,
            value: Expr::Select {
                cond: Box::new(Expr::compare(CompareOp::Gt, Expr::Var(a), Expr::Var(b))),
                then: Box::new(Expr::arith(ArithOp::Div, Expr::Var(a), Expr::Var(b))),
                otherwise: Box::new(Expr::Var(a)),
            },
        },
        store("b2", Expr::Var(selected), load("b0", Expr::u32(0))),
        Stmt::Return,
    ];
    let simplified = simplify(body, &params(), None);
    let debug = format!("{simplified:#?}");
    assert!(
        !debug.contains("to: U32"),
        "div with unknown scalar type must not narrow to u32 without restoring type: {debug}"
    );
}

#[test]
fn packed_load_alignment_survives_lane_simplification() {
    for align in [AlignFact::Bytes(1), AlignFact::Bytes(4)] {
        let value = expr::packed_load_aligned(
            Place::Buffer {
                param: "packed".into(),
                index: Box::new(Expr::u32(0)),
            },
            AccessWidth::W4,
            align,
        );
        let body = vec![store("b2", Expr::u32(0), value)];
        let result = simplify(body, &params(), None);
        let [
            Stmt::Store {
                value: Expr::PackedLoad { align: actual, .. },
                ..
            },
        ] = result.as_slice()
        else {
            panic!("expected packed store, got {result:?}");
        };
        assert_eq!(*actual, align);
    }
}

#[test]
fn reassigned_surviving_arm_keeps_fault_and_trapping_conversion() {
    for exits_then in [true, false] {
        let x = Expr::Var(VarId(0));
        let cond = Expr::compare(
            if exits_then {
                CompareOp::Ge
            } else {
                CompareOp::Lt
            },
            x.clone(),
            int(10),
        );
        let assignment = vec![Stmt::Assign {
            var: VarId(0),
            value: int(1_000_000_000_000),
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
            Stmt::If {
                cond: Expr::compare(CompareOp::Lt, x.clone(), int(10)),
                then_block: Vec::new(),
                else_block: vec![Stmt::Fault(FaultRecord {
                    code: FAULT_FATAL_ARITHMETIC,
                    detail: None,
                })],
            },
            store(
                "b2",
                int(0),
                Expr::Convert {
                    value: Box::new(x),
                    to: ScalarType::I32,
                    policy: StorePolicy::Trapping,
                    rounding: radix_kir::ir::Rounding::NearestEven,
                },
            ),
        ];
        let mut facts = Facts::analyze(&body, &params(), None);
        let pruned = prune_block(body.clone(), &mut facts, &[], &mut HashMap::new());
        assert!(has_fault(&pruned), "{pruned:#?}");
        let mut narrow_body = body;
        narrow_body.remove(2);
        let mut facts = Facts::analyze(&narrow_body, &params(), None);
        let narrowed = narrow_block(narrow_body, &mut facts, &params());
        assert!(
            any(&narrowed, &|stmt| match stmt {
                Stmt::Store { value, .. } => any_expr(value, &|expr| matches!(
                    expr,
                    Expr::Convert {
                        to: ScalarType::I32,
                        policy: StorePolicy::Trapping,
                        ..
                    }
                )),
                _ => false,
            }),
            "{narrowed:#?}"
        );
    }
}

#[test]
fn reassigned_symbolic_bound_does_not_survive_exit_arm() {
    let x = Expr::Var(VarId(0));
    let bound = Expr::Var(VarId(1));
    let cond = Expr::compare(CompareOp::Lt, x, bound);
    let body = vec![
        Stmt::Var {
            var: VarId(0),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Var {
            var: VarId(1),
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::If {
            cond: cond.clone(),
            then_block: vec![Stmt::Assign {
                var: VarId(1),
                value: int(0),
            }],
            else_block: vec![Stmt::Return],
        },
        Stmt::If {
            cond,
            then_block: vec![],
            else_block: vec![Stmt::Fault(FaultRecord {
                code: FAULT_FATAL_ARITHMETIC,
                detail: None,
            })],
        },
    ];
    let mut facts = Facts::analyze(&body, &params(), None);
    let pruned = prune_block(body, &mut facts, &[], &mut HashMap::new());
    assert!(has_fault(&pruned), "{pruned:#?}");
}

#[test]
fn loop_written_variable_invalidates_incoming_assumption() {
    let x = VarId(0);
    let cond = Expr::compare(CompareOp::Eq, Expr::Var(x), int(0));
    let inner = vec![
        Stmt::If {
            cond: cond.clone(),
            then_block: vec![store("b2", int(0), int(1))],
            else_block: vec![store("b2", int(0), int(2))],
        },
        Stmt::Assign {
            var: x,
            value: to_i64(load("b0", int(0))),
        },
    ];
    let loops = vec![
        Stmt::For {
            var: VarId(1),
            from: int(0),
            to: int(3),
            step: Size::lit(1),
            law: None,
            body: inner.clone(),
        },
        Stmt::Loop { body: inner },
    ];
    for stmt in loops {
        let block = vec![stmt];
        let mut facts =
            Facts::analyze_without_checks_with_assumptions(&block, &params(), None, &[]);
        let pruned = prune_block(
            block,
            &mut facts,
            &[(cond.clone(), true)],
            &mut HashMap::new(),
        );
        let body = match &pruned[0] {
            Stmt::For { body, .. } | Stmt::Loop { body } => body,
            _ => panic!("expected loop: {pruned:#?}"),
        };
        assert!(
            matches!(&body[0], Stmt::If { then_block, else_block, .. } if !then_block.is_empty() && !else_block.is_empty()),
            "{pruned:#?}"
        );
    }
}

#[test]
fn data_dependent_float_fault_sites_survive_lane_simplification() {
    let value = VarId(200);
    let fault = |code| Stmt::Fault(FaultRecord { code, detail: None });
    let body = vec![
        Stmt::Let {
            var: value,
            value: load("b0", Expr::u32(0)),
        },
        Stmt::If {
            cond: Expr::compare(
                CompareOp::Lt,
                Expr::arith(ArithOp::Add, Expr::Var(value), Expr::f32(2.5)),
                Expr::f32(0.0),
            ),
            then_block: vec![fault(101)],
            else_block: vec![],
        },
        Stmt::If {
            cond: Expr::compare(CompareOp::Lt, Expr::Var(value), Expr::f32(0.0)),
            then_block: vec![fault(102)],
            else_block: vec![],
        },
        store("b2", Expr::u32(0), Expr::Var(value)),
    ];
    let simplified = simplify(body, &params(), None);
    let codes: Vec<_> = simplified
        .iter()
        .filter_map(|stmt| match stmt {
            Stmt::If { then_block, .. } => match then_block.as_slice() {
                [Stmt::Fault(record)] => Some(record.code),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(codes, vec![101, 102], "{simplified:#?}");
}

#[test]
fn a_seeded_prelaunch_bound_prunes_the_lane_assert_fault() {
    // A top-of-kernel `assert H ∈ 1 … 4096` stays in the device body, where it
    // lowers to a guard plus a fatal bounds fault. The host prelaunch companion
    // proves the same predicate, so seeding it as an assumption must leave no
    // per-lane check: the body keeps its store only.
    let h = expr::scalar_of("h_dim");
    let guard = |cond: Expr| Stmt::If {
        cond,
        then_block: vec![Stmt::Fault(FaultRecord {
            code: FAULT_FATAL_BOUNDS,
            detail: None,
        })],
        else_block: Vec::new(),
    };
    let body = vec![
        guard(Expr::Unary(
            UnaryOp::Not,
            Box::new(Expr::compare(CompareOp::Ge, h.clone(), int(1))),
        )),
        guard(Expr::compare(CompareOp::Gt, h.clone(), int(4096))),
        store("b2", Expr::u32(0), int(1)),
    ];
    let mut params = params();
    params.push(Param::Scalar {
        name: "h_dim".to_owned(),
        ty: Type::Scalar(ScalarType::I32),
    });

    let unseeded = crate::lane::simplify::simplify_with_rounded_reads_and_assumptions(
        body.clone(),
        &params,
        None,
        &HashMap::new(),
        &[],
    );
    assert!(has_fault(&unseeded), "{unseeded:#?}");

    let assumptions = vec![
        Expr::compare(CompareOp::Ge, h.clone(), int(1)),
        Expr::compare(CompareOp::Le, h, int(4096)),
    ];
    let seeded = crate::lane::simplify::simplify_with_rounded_reads_and_assumptions(
        body,
        &params,
        None,
        &HashMap::new(),
        &assumptions,
    );
    assert!(!has_fault(&seeded), "{seeded:#?}");
    assert!(
        !any(&seeded, &|stmt| matches!(stmt, Stmt::If { .. })),
        "no per-lane check survives: {seeded:#?}"
    );
    assert!(
        any(&seeded, &|stmt| matches!(stmt, Stmt::Store { .. })),
        "the checkless body still stores: {seeded:#?}"
    );
}

#[test]
fn a_seeded_prelaunch_bound_prunes_the_lane_require_return() {
    // `require P throw ...` lowers to a guard whose taken arm returns the error
    // from the lane. The host prelaunch companion proves `P`, so seeding it as
    // an assumption must leave the body without the per-lane return.
    let h = expr::scalar_of("h_dim");
    let within = Expr::Arith(
        ArithOp::And,
        Box::new(Expr::compare(CompareOp::Ge, h.clone(), int(1))),
        Box::new(Expr::compare(CompareOp::Le, h, int(4096))),
    );
    let guard = |cond: Expr| Stmt::If {
        cond,
        then_block: vec![Stmt::Return],
        else_block: Vec::new(),
    };
    let body = vec![
        guard(Expr::Unary(UnaryOp::Not, Box::new(within.clone()))),
        store("b2", Expr::u32(0), int(1)),
    ];
    let mut params = params();
    params.push(Param::Scalar {
        name: "h_dim".to_owned(),
        ty: Type::Scalar(ScalarType::I32),
    });

    let unseeded = crate::lane::simplify::simplify_with_rounded_reads_and_assumptions(
        body.clone(),
        &params,
        None,
        &HashMap::new(),
        &[],
    );
    assert!(
        any(&unseeded, &|stmt| matches!(stmt, Stmt::Return)),
        "{unseeded:#?}"
    );

    let seeded = crate::lane::simplify::simplify_with_rounded_reads_and_assumptions(
        body,
        &params,
        None,
        &HashMap::new(),
        &[within],
    );
    assert!(
        !any(&seeded, &|stmt| matches!(stmt, Stmt::Return)),
        "no per-lane return survives: {seeded:#?}"
    );
    assert!(
        !any(&seeded, &|stmt| matches!(stmt, Stmt::If { .. })),
        "no per-lane check survives: {seeded:#?}"
    );
    assert!(
        any(&seeded, &|stmt| matches!(stmt, Stmt::Store { .. })),
        "the checkless body still stores: {seeded:#?}"
    );
}

#[test]
fn wrapping_float_literal_conversion_is_not_folded() {
    let value = Expr::Convert {
        value: Box::new(Expr::Const(Constant::Float {
            ty: ScalarType::F64,
            value: 0.0,
        })),
        to: ScalarType::F32,
        policy: StorePolicy::Wrapping,
        rounding: Rounding::NearestEven,
    };
    let body = vec![store("b2", Expr::u32(0), value)];
    assert_eq!(simplify(body.clone(), &params(), None), body);
}

#[test]
fn shifted_rank_two_bounds_keep_both_fallback_arms() {
    let index = to_i64(lane());
    let row = Expr::arith(
        ArithOp::Add,
        Expr::arith(ArithOp::Div, index.clone(), int(3)),
        int(1),
    );
    let col = Expr::arith(
        ArithOp::Add,
        Expr::arith(ArithOp::Rem, index.clone(), int(3)),
        int(1),
    );
    let inside = Expr::arith(
        ArithOp::And,
        Expr::compare(CompareOp::Lt, row.clone(), int(2)),
        Expr::compare(CompareOp::Lt, col.clone(), int(3)),
    );
    let body = vec![
        Stmt::If {
            cond: Expr::compare(CompareOp::Ge, index.clone(), int(6)),
            then_block: vec![Stmt::Return],
            else_block: vec![],
        },
        Stmt::If {
            cond: inside,
            then_block: vec![store(
                "b2",
                index.clone(),
                load(
                    "b0",
                    Expr::arith(ArithOp::Add, Expr::arith(ArithOp::Mul, row, int(3)), col),
                ),
            )],
            else_block: vec![store("b2", index, Expr::f32(99.0))],
        },
    ];
    let launch = Launch::linear(
        Size::lit(LANE_WORKGROUP),
        Size::lit(6).div_ceil(Size::lit(LANE_WORKGROUP)),
    );
    let result = simplify(body, &params(), Some(&launch));
    let branch = result
        .iter()
        .find_map(|stmt| match stmt {
            Stmt::If {
                cond: Expr::Arith(ArithOp::And, row, col),
                then_block,
                else_block,
            } => Some((row, col, then_block, else_block)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("two-axis bounds branch lost: {result:#?}"));
    assert!(
        matches!(branch.0.as_ref(), Expr::Compare(CompareOp::Lt, _, bound) if **bound == int(2))
    );
    assert!(
        matches!(branch.1.as_ref(), Expr::Compare(CompareOp::Lt, _, bound) if **bound == int(3))
    );
    assert!(matches!(
        branch.2.as_slice(),
        [Stmt::Store {
            value: Expr::Load { .. },
            ..
        }]
    ));
    assert!(
        matches!(branch.3.as_slice(), [Stmt::Store { value, .. }] if *value == Expr::f32(99.0))
    );
}

#[test]
fn lane_simplify_preserves_fma_and_rsqrt_without_fusing_separate_arithmetic() {
    use radix_kir::ir::MathFn;

    let a = load("b0", int(0));
    let b = load("b1", int(0));
    let c = Expr::f32(-1.0);
    let rsqrt = Expr::math(MathFn::Rsqrt, vec![a.clone()]);
    let fma = Expr::Fma(
        Box::new(rsqrt.clone()),
        Box::new(b.clone()),
        Box::new(c.clone()),
    );
    let separate = Expr::arith(ArithOp::Add, Expr::arith(ArithOp::Mul, rsqrt, b), c);
    let body = vec![
        store("b2", int(0), fma.clone()),
        store("b2", int(1), separate.clone()),
    ];
    let result = simplify(body, &params(), None);
    assert_eq!(
        result,
        vec![store("b2", int(0), fma), store("b2", int(1), separate)]
    );
}

#[test]
fn division_loop_bound_remains_bound_before_loop() {
    let bound = VarId(12);
    let body = vec![
        Stmt::Let {
            var: bound,
            value: Expr::arith(ArithOp::Div, expr::scalar_of("n"), int(4)),
        },
        Stmt::For {
            var: VarId(13),
            from: int(0),
            to: Expr::Var(bound),
            step: Size::lit(1),
            law: None,
            body: vec![store("b2", Expr::Var(VarId(13)), int(1))],
        },
    ];
    let mut parameters = params();
    parameters.push(Param::Scalar {
        name: "n".into(),
        ty: Type::Scalar(ScalarType::I64),
    });
    let result = simplify(body, &parameters, None);
    assert!(
        result
            .iter()
            .any(|s| matches!(s, Stmt::Let { var, .. } if *var == bound)),
        "{result:#?}"
    );
    assert!(
        result
            .iter()
            .any(|s| matches!(s, Stmt::For { to: Expr::Var(v), .. } if *v == bound)),
        "{result:#?}"
    );
}

#[test]
fn nonnegative_wide_division_uses_unsigned_carrier_after_assert() {
    let x = expr::scalar_of("x");
    let guard = Stmt::If {
        cond: Expr::compare(CompareOp::Lt, x.clone(), int(0)),
        then_block: vec![Stmt::Fault(FaultRecord {
            code: FAULT_FATAL_ARITHMETIC,
            detail: None,
        })],
        else_block: vec![],
    };
    let divide = store(
        "b2",
        Expr::u32(0),
        Expr::arith(ArithOp::Div, x.clone(), int(3)),
    );
    let remainder = store("b2", Expr::u32(1), Expr::arith(ArithOp::Rem, x, int(3)));
    let mut parameters = params();
    parameters.push(Param::Scalar {
        name: "x".into(),
        ty: Type::Scalar(ScalarType::I64),
    });
    for (guarded, expected) in [(true, true), (false, false)] {
        let mut body = vec![];
        if guarded {
            body.push(guard.clone());
        }
        body.extend([divide.clone(), remainder.clone()]);
        let result = simplify(body, &parameters, None);
        for op in [ArithOp::Div, ArithOp::Rem] {
            let found = any(&result, &|stmt| match stmt {
                Stmt::Store { value, .. } => any_expr(value, &|e| {
                    matches!(e,
                    Expr::Arith(found, a, b) if *found == op && matches!(a.as_ref(), Expr::Convert { to: ScalarType::U64, .. }) && matches!(b.as_ref(), Expr::Convert { to: ScalarType::U64, .. }))
                }),
                _ => false,
            });
            assert_eq!(found, expected, "guarded={guarded}, op={op:?}: {result:#?}");
        }
    }
}

#[test]
fn wide_division_invalidated_and_branch_bounds() {
    let x = VarId(70);
    let value = Expr::Var(x);
    let positive = Expr::compare(CompareOp::Lt, value.clone(), int(0));
    let failure = Stmt::Fault(FaultRecord {
        code: FAULT_FATAL_ARITHMETIC,
        detail: None,
    });
    let division = store(
        "b2",
        Expr::u32(0),
        Expr::arith(ArithOp::Div, value.clone(), int(3)),
    );
    let init = vec![
        Stmt::Var {
            var: x,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: x,
            value: expr::scalar_of("x"),
        },
    ];
    let guard = Stmt::If {
        cond: positive.clone(),
        then_block: vec![failure.clone()],
        else_block: vec![],
    };
    let stale = [
        init.clone(),
        vec![
            guard,
            Stmt::Assign {
                var: x,
                value: expr::scalar_of("y"),
            },
            division.clone(),
        ],
    ]
    .concat();
    let join = [
        init,
        vec![
            Stmt::If {
                cond: Expr::compare(CompareOp::Eq, expr::scalar_of("y"), int(0)),
                then_block: vec![Stmt::If {
                    cond: positive,
                    then_block: vec![failure],
                    else_block: vec![],
                }],
                else_block: vec![],
            },
            division,
        ],
    ]
    .concat();
    let mut parameters = params();
    for name in ["x", "y"] {
        parameters.push(Param::Scalar {
            name: name.into(),
            ty: Type::Scalar(ScalarType::I64),
        });
    }
    for body in [stale, join] {
        let result = simplify(body, &parameters, None);
        assert!(
            any(&result, &|stmt| match stmt {
                Stmt::Store { value, .. } => any_expr(
                    value,
                    &|e| matches!(e, Expr::Arith(ArithOp::Div, a, _) if !matches!(a.as_ref(), Expr::Convert { to: ScalarType::U64 | ScalarType::U32, .. }))
                ),
                _ => false,
            }),
            "{result:#?}"
        );
    }
}

#[test]
fn windowed_lane_product_copy_chain_prunes_overflow_fault() {
    let v_first = VarId(1);
    let v_lane = VarId(2);
    let v_warp = VarId(3);
    let v_prod = VarId(4);
    let v_copy = VarId(5);
    let v_sum = VarId(6);
    let mut parameters = params();
    parameters.push(Param::Range {
        name: "lanes".into(),
    });
    let fault_cond = |v: VarId| {
        Expr::arith(
            ArithOp::Or,
            Expr::compare(CompareOp::Lt, Expr::Var(v), int(i128::from(i32::MIN))),
            Expr::compare(CompareOp::Gt, Expr::Var(v), int(i128::from(i32::MAX))),
        )
    };
    let fault = || {
        Stmt::Fault(FaultRecord {
            code: 1,
            detail: None,
        })
    };
    let body = vec![
        Stmt::Let {
            var: v_first,
            value: expr::convert(
                Expr::Extract {
                    vector: Box::new(Expr::RangeOf("lanes".into())),
                    lane: 0,
                },
                ScalarType::U64,
            ),
        },
        Stmt::Let {
            var: v_lane,
            value: Expr::arith(
                ArithOp::Add,
                Expr::Var(v_first),
                expr::convert(Expr::ThreadId(radix_kir::ir::Axis::X), ScalarType::U64),
            ),
        },
        Stmt::If {
            cond: Expr::compare(
                CompareOp::Ge,
                Expr::Var(v_lane),
                expr::convert(
                    Expr::Extract {
                        vector: Box::new(Expr::RangeOf("lanes".into())),
                        lane: 1,
                    },
                    ScalarType::U64,
                ),
            ),
            then_block: vec![Stmt::Return],
            else_block: vec![],
        },
        Stmt::Let {
            var: v_warp,
            value: expr::convert(
                Expr::arith(
                    ArithOp::Shr,
                    expr::convert(Expr::Var(v_lane), ScalarType::U32),
                    Expr::Const(Constant::Int {
                        ty: ScalarType::U32,
                        value: 5,
                    }),
                ),
                ScalarType::I64,
            ),
        },
        Stmt::Let {
            var: v_prod,
            value: Expr::arith(ArithOp::Mul, Expr::Var(v_warp), int(4096)),
        },
        Stmt::Let {
            var: v_copy,
            value: Expr::Var(v_prod),
        },
        Stmt::If {
            cond: fault_cond(v_copy),
            then_block: vec![fault()],
            else_block: vec![],
        },
        Stmt::Let {
            var: v_sum,
            value: Expr::arith(ArithOp::Add, Expr::Var(v_copy), int(4095)),
        },
        Stmt::If {
            cond: fault_cond(v_sum),
            then_block: vec![fault()],
            else_block: vec![],
        },
        Stmt::Store {
            target: Place::Buffer {
                param: "out".into(),
                index: Box::new(int(0)),
            },
            value: Expr::Var(v_sum),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: AlignFact::Element,
        },
    ];
    let result = simplify(body, &parameters, None);
    let fault_count = result
        .iter()
        .filter(|stmt| any(&vec![(*stmt).clone()], &|s| matches!(s, Stmt::Fault(_))))
        .count();
    assert_eq!(
        fault_count, 1,
        "second fault on `w_base + 4095` should be pruned once RangeOf substitutes: {result:#?}"
    );
}

#[test]
fn simplify_rewrites_scaled_residual_epilogue_scale_var() {
    use radix_kir::FragEpilogue;
    use radix_kir::fragment::FragId;

    // Subst only inlines integer/bool single-assignment bindings; a Var scale
    // of that kind must still be rewritten inside the epilogue (not cloned).
    let scale = VarId(0);
    let body = vec![
        Stmt::Let {
            var: scale,
            value: Expr::u32(2),
        },
        Stmt::FragStore {
            frag: FragId(0),
            to: Place::Buffer {
                param: "b2".into(),
                index: Box::new(Expr::u32(0)),
            },
            pitch: Expr::u32(8),
            epilogue: Some(FragEpilogue::ScaledResidual {
                residual: Place::Buffer {
                    param: "b2".into(),
                    index: Box::new(Expr::u32(0)),
                },
                scale: Expr::Var(scale),
            }),
        },
    ];
    let simplified = simplify(body, &params(), None);
    assert_eq!(
        simplified,
        vec![Stmt::FragStore {
            frag: FragId(0),
            to: Place::Buffer {
                param: "b2".into(),
                index: Box::new(Expr::u32(0)),
            },
            pitch: Expr::u32(8),
            epilogue: Some(FragEpilogue::ScaledResidual {
                residual: Place::Buffer {
                    param: "b2".into(),
                    index: Box::new(Expr::u32(0)),
                },
                scale: Expr::u32(2),
            }),
        }],
        "{simplified:#?}"
    );
}

#[test]
fn integer_select_snapshot_keeps_ten_when_its_predicate_reads_a_mutable() {
    // Two writes keep `i` out of definitions. The select must stay at the
    // binding, where `i` is still 0, so the store captures 10.
    let i = VarId(1);
    let t = VarId(2);
    let body = vec![
        Stmt::Var {
            var: i,
            ty: Type::Scalar(ScalarType::I64),
        },
        Stmt::Assign {
            var: i,
            value: int(0),
        },
        Stmt::Let {
            var: t,
            value: Expr::Select {
                cond: Box::new(Expr::compare(CompareOp::Eq, Expr::Var(i), int(0))),
                then: Box::new(int(10)),
                otherwise: Box::new(int(20)),
            },
        },
        Stmt::Assign {
            var: i,
            value: int(1),
        },
        store("b2", Expr::u32(0), Expr::Var(t)),
    ];
    let simplified = after_unroll(body);
    let let_at = simplified.iter().position(|stmt| {
        matches!(
            stmt,
            Stmt::Let {
                var,
                value: Expr::Select {
                    cond,
                    then,
                    otherwise,
                },
            } if *var == t
                && matches!(cond.as_ref(), Expr::Compare(CompareOp::Eq, left, right)
                    if matches!(left.as_ref(), Expr::Var(found) if *found == i)
                        && is_int(right, 0))
                && is_int(then, 10)
                && is_int(otherwise, 20)
        )
    });
    let stored = simplified.iter().find_map(|stmt| match stmt {
        Stmt::Store { value, .. } => Some(value),
        _ => None,
    });
    assert_eq!(stored, Some(&Expr::Var(t)), "{simplified:#?}");
    let second_write = simplified.iter().rposition(
        |stmt| matches!(stmt, Stmt::Assign { var, value } if *var == i && is_int(value, 1)),
    );
    assert!(
        let_at.is_some_and(|at| second_write.is_some_and(|write| at < write)),
        "the select must be bound before i becomes 1: {simplified:#?}"
    );
}
