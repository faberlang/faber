//! The capability report over a program that names many operations.

use crate::common;

use common::*;
use radix_kir::capability::{self, Feature};
use radix_kir::ir::{AtomicOp, DotOrder, MemoryOrder, Scope};
use radix_kir::param::Access;
use radix_kir::types::{AccessWidth, ElemType, Packed, ScalarType, Type, VectorWidth};
use radix_kir::{Expr, Param, Stmt, Target};

fn busy_program(target: &Target) -> radix_kir::Program {
    let body = vec![
        Stmt::Let {
            var: v(0),
            value: Expr::Dot {
                a: Box::new(Expr::load(
                    buf("w", lit(0)),
                    AccessWidth::W4,
                    radix_kir::AlignFact::Bytes(16),
                )),
                b: Box::new(Expr::load(
                    buf("w", lit(4)),
                    AccessWidth::W4,
                    radix_kir::AlignFact::Bytes(16),
                )),
                width: AccessWidth::W4,
                order: DotOrder::Target,
            },
        },
        Stmt::Let {
            var: v(1),
            value: Expr::MulHi(Box::new(lit(3)), Box::new(lit(5))),
        },
        Stmt::Let {
            var: v(2),
            value: Expr::SubgroupShuffle {
                value: Box::new(var(0)),
                src_lane: Box::new(lit(1)),
            },
        },
        Stmt::Atomic {
            op: AtomicOp::Add,
            target: buf("count", lit(0)),
            value: lit(1),
            expected: None,
            scope: Scope::Device,
            order: MemoryOrder::Relaxed,
            result: None,
        },
        Stmt::Var {
            var: v(3),
            ty: Type::Decimal128,
        },
    ];
    let params = vec![
        Param::Buffer {
            name: "w".into(),
            elem: ElemType::Packed(Packed { bits: 4, block: 32 }),
            access: Access::Read,
            align: radix_kir::AlignFact::Element,
        },
        Param::buffer("count", ScalarType::U32, Access::ReadWrite),
        Param::Scalar {
            name: "scale".into(),
            ty: Type::Scalar(ScalarType::F64),
        },
        Param::Scalar {
            name: "pair".into(),
            ty: Type::Vector {
                elem: ScalarType::F32,
                width: VectorWidth::W2,
            },
        },
    ];
    program(target, params, body)
}

fn features(list: &[radix_kir::Requirement]) -> Vec<Feature> {
    list.iter().map(|r| r.feature).collect()
}

#[test]
fn needs_are_sorted_named_and_deduplicated() {
    let program = busy_program(&Target::metal());
    let needs = capability::required(&program);
    assert_eq!(
        features(&needs),
        vec![
            Feature::SubgroupShuffle,
            Feature::AtomicDevice,
            Feature::Dot,
            Feature::MulHi,
            Feature::Decimal128,
            Feature::Packed,
            Feature::Float64,
        ]
    );
}

#[test]
fn metal_lacks_float64_and_nothing_else() {
    let report = capability::report(&busy_program(&Target::metal()), &Target::metal());
    assert_eq!(features(&report.missing), vec![Feature::Float64]);
    assert!(
        report.render().ends_with("missing on metal: float64\n"),
        "{}",
        report.render()
    );
}

#[test]
fn wgsl_lacks_most_of_it() {
    let wgsl = Target::wgsl();
    let report = capability::report(&busy_program(&wgsl), &wgsl);
    assert_eq!(
        features(&report.missing),
        vec![
            Feature::SubgroupShuffle,
            Feature::MulHi,
            Feature::Decimal128,
            Feature::Float64
        ]
    );
    assert!(!report.is_supported());
}

#[test]
fn nvptx_supports_all_of_it() {
    let nv = Target::nvptx_sm80();
    let report = capability::report(&busy_program(&nv), &nv);
    assert!(report.is_supported(), "{}", report.render());
}

#[test]
fn the_validator_refuses_with_the_same_names() {
    let wgsl = Target::wgsl();
    let errors = radix_kir::validate(&busy_program(&wgsl), &wgsl).unwrap_err();
    let text = errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n");
    for name in ["subgroup-shuffle", "mul-hi", "decimal128", "float64"] {
        assert!(text.contains(name), "{text}");
    }
}

#[test]
fn a_program_with_no_named_operations_needs_nothing() {
    let t = Target::cranelift();
    let report = capability::report(&program(&t, io_params(), vec![]), &t);
    assert_eq!(
        report.render(),
        "needs: nothing named\nsupported on cranelift\n"
    );
}

fn i64_value(value: i128) -> Expr {
    Expr::Const(radix_kir::ir::Constant::Int {
        ty: ScalarType::I64,
        value,
    })
}

fn wide_test_program(
    value: Expr,
    output: ScalarType,
    policy: radix_kir::ir::StorePolicy,
) -> radix_kir::Program {
    let target = Target::cranelift();
    let params = vec![
        Param::Scalar {
            name: "a".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("out", output, Access::Write),
    ];
    program(
        &target,
        params,
        vec![Stmt::Store {
            target: buf("out", lit(0)),
            value,
            width: AccessWidth::W1,
            policy,
            align: radix_kir::AlignFact::Element,
        }],
    )
}

fn add_one() -> Expr {
    Expr::arith(
        radix_kir::ir::ArithOp::Add,
        Expr::ScalarOf("a".into()),
        i64_value(1),
    )
}

fn needs_wide(program: &radix_kir::Program) -> bool {
    capability::required(program).iter().any(|r| {
        matches!(
            r.feature,
            Feature::WideIntegerCarrier | Feature::WideUnsignedCarrier
        )
    })
}

fn as_i64(value: Expr) -> Expr {
    Expr::Convert {
        value: Box::new(value),
        to: ScalarType::I64,
        policy: radix_kir::ir::StorePolicy::Plain,
        rounding: radix_kir::ir::Rounding::NearestEven,
    }
}

fn checked_bounds(id: u32, compare: radix_kir::ir::CompareOp, limit: Expr) -> Stmt {
    Stmt::If {
        cond: Expr::compare(compare, var(id), limit),
        then_block: vec![Stmt::Fault(radix_kir::ir::FaultRecord {
            code: radix_kir::FAULT_FATAL_BOUNDS,
            detail: Some(var(id)),
        })],
        else_block: vec![],
    }
}

fn checked_index_program(
    value: Expr,
    target: &Target,
    interposed_store: bool,
) -> radix_kir::Program {
    use radix_kir::ir::{CompareOp, StorePolicy};

    let mut body = vec![Stmt::Let { var: v(0), value }];
    if interposed_store {
        body.push(Stmt::Store {
            target: buf("out", lit(0)),
            value: i64_value(0),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        });
    }
    body.extend([
        checked_bounds(0, CompareOp::Lt, i64_value(0)),
        checked_bounds(
            0,
            CompareOp::Ge,
            Expr::ExtentOf {
                buffer: "data".into(),
                axis: 0,
            },
        ),
        Stmt::Store {
            target: buf("out", lit(0)),
            value: Expr::load(
                buf("data", var(0)),
                AccessWidth::W1,
                radix_kir::AlignFact::Element,
            ),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
    ]);
    program(
        target,
        vec![
            Param::Scalar {
                name: "coord".into(),
                ty: ScalarType::I64.into(),
            },
            Param::Scalar {
                name: "x".into(),
                ty: ScalarType::I64.into(),
            },
            Param::Scalar {
                name: "y".into(),
                ty: ScalarType::I64.into(),
            },
            Param::Scalar {
                name: "z".into(),
                ty: ScalarType::I64.into(),
            },
            Param::Scalar {
                name: "w".into(),
                ty: ScalarType::I64.into(),
            },
            Param::buffer("data", ScalarType::I64, Access::Read),
            Param::buffer("out", ScalarType::I64, Access::Write),
        ],
        body,
    )
}

fn stepped_index() -> Expr {
    use radix_kir::ir::ArithOp;

    Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            as_i64(Expr::ScalarOf("coord".into())),
            as_i64(Expr::ExtentOf {
                buffer: "data".into(),
                axis: 1,
            }),
        ),
        i64_value(1),
    )
}

fn extent_bounds_program(duplicate_axis: bool) -> radix_kir::Program {
    use radix_kir::build::expr;
    use radix_kir::build::{KernelBuilder, ProgramBuilder};
    use radix_kir::ir::CompareOp;
    use radix_kir::{KernelTier, Launch, Size};

    let target = Target::metal();
    let mut kernel = KernelBuilder::new("extent_bounds");
    let indices = kernel.buffer("indices", ScalarType::I64, Access::Read);
    let _data = kernel.buffer("data", ScalarType::F32, Access::Read);
    let extent0 = expr::convert(kernel.extent("data", 0), ScalarType::I64);
    let extent1 = if duplicate_axis {
        extent0.clone()
    } else {
        expr::convert(kernel.extent("data", 1), ScalarType::I64)
    };
    let count = expr::mul(extent0, extent1);
    let index = indices.load(expr::convert(expr::thread_x(), ScalarType::I64));
    kernel.if_then(Expr::compare(CompareOp::Ge, index, count), |_| {});
    let mut program = ProgramBuilder::new("extent_bounds", &target, KernelTier::Default);
    program.stage(kernel.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    program.build()
}

#[test]
fn launch_checked_extent_products_avoid_false_wide_carrier_refusals() {
    assert!(
        !needs_wide(&extent_bounds_program(false)),
        "distinct axes of one launched buffer are bounded by INDEX_LIMIT"
    );
    assert!(
        needs_wide(&extent_bounds_program(true)),
        "a repeated axis has no dispatcher product proof"
    );
}

#[test]
fn checked_index_arithmetic_uses_its_immediate_bounds_fault_as_the_overflow_guard() {
    use radix_kir::ir::{ArithOp, StorePolicy};

    let targets = [Target::cranelift(), Target::metal(), Target::nvptx_sm80()];
    for target in &targets {
        let stepped = checked_index_program(stepped_index(), target, false);
        assert!(
            !needs_wide(&stepped),
            "{}: stepped index needs no wide carrier: {:?}",
            target.id,
            capability::required(&stepped)
        );

        let shifted = Expr::arith(
            ArithOp::Mul,
            Expr::arith(
                ArithOp::Sub,
                as_i64(Expr::ScalarOf("coord".into())),
                i64_value(1),
            ),
            as_i64(Expr::ExtentOf {
                buffer: "data".into(),
                axis: 1,
            }),
        );
        let shifted = checked_index_program(shifted, target, false);
        assert!(
            !needs_wide(&shifted),
            "{}: shifted index needs no wide carrier: {:?}",
            target.id,
            capability::required(&shifted)
        );
    }

    let cancelling_products = Expr::arith(
        ArithOp::Sub,
        Expr::arith(
            ArithOp::Mul,
            Expr::ScalarOf("x".into()),
            Expr::ScalarOf("y".into()),
        ),
        Expr::arith(
            ArithOp::Mul,
            Expr::ScalarOf("z".into()),
            Expr::ScalarOf("w".into()),
        ),
    );
    assert!(needs_wide(&checked_index_program(
        cancelling_products,
        &Target::cranelift(),
        false,
    )));

    let unchecked = program(
        &Target::cranelift(),
        vec![
            Param::Scalar {
                name: "coord".into(),
                ty: ScalarType::I64.into(),
            },
            Param::buffer("data", ScalarType::I64, Access::Write),
        ],
        vec![Stmt::Store {
            target: buf("data", stepped_index()),
            value: i64_value(0),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        }],
    );
    assert!(needs_wide(&unchecked), "an unchecked index remains refused");

    let interposed = checked_index_program(stepped_index(), &Target::cranelift(), true);
    assert!(
        needs_wide(&interposed),
        "a store between the binding and its bounds checks breaks dominance"
    );
}

#[test]
fn proven_index_wrap_sites_share_the_checked_index_thresholds() {
    use radix_kir::ir::ArithOp;
    use radix_kir::range::Facts;

    let index = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            as_i64(Expr::ScalarOf("lane".into())),
            Expr::ExtentOf {
                buffer: "b".into(),
                axis: 1,
            },
        ),
        var(0),
    );
    let body = vec![Stmt::For {
        var: v(0),
        from: i64_value(0),
        to: i64_value(64),
        step: radix_kir::Size::lit(1),
        law: None,
        body: vec![Stmt::Let {
            var: v(1),
            value: index.clone(),
        }],
    }];
    let params = vec![Param::Scalar {
        name: "lane".into(),
        ty: ScalarType::I64.into(),
    }];
    let mut facts = Facts::analyze(&body, &params, None);
    assert_eq!(
        radix_kir::proven_index_wrap_sites(&index, &mut facts),
        vec![Vec::<usize>::new(), vec![0]],
        "the proven root and its admitted product are both wrapped"
    );

    let cancelling_products = Expr::arith(
        ArithOp::Sub,
        Expr::arith(
            ArithOp::Mul,
            Expr::ScalarOf("x".into()),
            Expr::ScalarOf("y".into()),
        ),
        Expr::arith(
            ArithOp::Mul,
            Expr::ScalarOf("z".into()),
            Expr::ScalarOf("w".into()),
        ),
    );
    let mut facts = Facts::standalone();
    assert_eq!(
        radix_kir::proven_index_wrap_sites(&cancelling_products, &mut facts),
        vec![Vec::<usize>::new()],
        "an unbounded sibling prevents admitting either inner product"
    );

    let bounded = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            i64_value(2),
            Expr::ExtentOf {
                buffer: "b".into(),
                axis: 1,
            },
        ),
        i64_value(1),
    );
    let mut facts = Facts::standalone();
    assert!(radix_kir::proven_index_wrap_sites(&bounded, &mut facts).is_empty());
}

/// Wrap the arithmetic at `paths` exactly as the lane lowering does.
fn wrap_at_paths(expr: &mut Expr, paths: &[Vec<usize>]) {
    use radix_kir::ir::ArithOp;
    let selected = paths.iter().any(Vec::is_empty);
    let Expr::Arith(op, left, right) = expr else {
        return;
    };
    if selected {
        *op = match *op {
            ArithOp::Add => ArithOp::WrapAdd,
            ArithOp::Sub => ArithOp::WrapSub,
            ArithOp::Mul => ArithOp::WrapMul,
            other => other,
        };
    }
    let child_paths = |index: usize| {
        paths
            .iter()
            .filter(|path| path.first() == Some(&index))
            .map(|path| path[1..].to_vec())
            .collect::<Vec<_>>()
    };
    wrap_at_paths(left, &child_paths(0));
    wrap_at_paths(right, &child_paths(1));
}

/// A rank-3 `[E, R, K]` lane offset `(e * R + r) * K + j`: every level of the
/// row-major offset is an admitted, unproven signed-word site, so all of them
/// are wrapped. Leaving an ancestor exact because a descendant is wrapped
/// reports `wide-integer-carrier` (i64 add and i64 mul) for a proven index.
#[test]
fn rank3_lane_offset_wraps_every_admitted_site() {
    use radix_kir::ir::ArithOp;
    use radix_kir::range::Facts;

    let extent = |axis: u8| Expr::ExtentOf {
        buffer: "w".into(),
        axis,
    };
    let index = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            Expr::arith(
                ArithOp::Add,
                Expr::arith(ArithOp::Mul, Expr::ScalarOf("e".into()), extent(1)),
                var(1),
            ),
            extent(2),
        ),
        var(0),
    );
    // Both axis variables are proven over their extents, as a lane and its
    // inner loop are: `e` is a run-time value and has no range of its own.
    let store = |index: Expr| Stmt::Store {
        target: buf("w", index),
        value: Expr::u32(0),
        width: AccessWidth::W1,
        policy: radix_kir::ir::StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    };
    let body = vec![Stmt::For {
        var: v(1),
        from: i64_value(0),
        to: extent(1),
        step: radix_kir::Size::lit(1),
        law: None,
        body: vec![Stmt::For {
            var: v(0),
            from: i64_value(0),
            to: extent(2),
            step: radix_kir::Size::lit(1),
            law: None,
            body: vec![store(index.clone())],
        }],
    }];
    let params = vec![
        Param::Scalar {
            name: "e".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("w", ScalarType::U32, Access::Write),
    ];
    let launch = radix_kir::Launch::linear(radix_kir::Size::lit(64), radix_kir::Size::lit(1));
    let mut facts = Facts::analyze(&body, &params, Some(&launch));
    let sites = radix_kir::proven_index_wrap_sites(&index, &mut facts);
    assert_eq!(
        sites,
        vec![Vec::<usize>::new(), vec![0], vec![0, 0], vec![0, 0, 0]],
        "a proven rank-3 offset wraps its whole expression, `* R` included"
    );

    let unwrapped = program(&Target::cranelift(), params.clone(), body.clone());
    assert!(
        needs_wide(&unwrapped),
        "the fixture must reproduce the unproven rank-3 offset"
    );
    let mut wrapped = index;
    wrap_at_paths(&mut wrapped, &sites);
    let body = vec![Stmt::For {
        var: v(1),
        from: i64_value(0),
        to: extent(1),
        step: radix_kir::Size::lit(1),
        law: None,
        body: vec![Stmt::For {
            var: v(0),
            from: i64_value(0),
            to: extent(2),
            step: radix_kir::Size::lit(1),
            law: None,
            body: vec![store(wrapped)],
        }],
    }];
    let wrapped = program(&Target::cranelift(), params, body);
    assert!(
        !needs_wide(&wrapped),
        "a proven rank-3 lane offset must not require a wide integer carrier"
    );
}

#[test]
fn checked_index_rejects_an_overflow_that_can_become_a_negative_multiplicand() {
    use radix_kir::ir::{ArithOp, CompareOp, StorePolicy};

    let scaled_u32 = |name: &str, factor: i128| {
        Expr::arith(
            ArithOp::Mul,
            as_i64(Expr::ScalarOf(name.into())),
            i64_value(factor),
        )
    };
    let subtraction_bound = 3 * (1_i128 << 29);
    let x_times_y = Expr::arith(
        ArithOp::Mul,
        Expr::ScalarOf("x".into()),
        Expr::ScalarOf("y".into()),
    );
    let before_scale = Expr::arith(
        ArithOp::Sub,
        Expr::arith(ArithOp::Sub, x_times_y, scaled_u32("p", subtraction_bound)),
        scaled_u32("q", subtraction_bound),
    );
    let multiplier = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Add,
            scaled_u32("k_hi", 1_i128 << 30),
            as_i64(Expr::ScalarOf("k_lo_a".into())),
        ),
        Expr::arith(
            ArithOp::Add,
            as_i64(Expr::ScalarOf("k_lo_b".into())),
            i64_value(1),
        ),
    );
    let offset = (1_i128 << 62) + (1_i128 << 32);
    // With p=3_000_000_000, q=3_000_000_001, x=5, and
    // y=((p+q)*subtraction_bound-1)/5, x*y overflows positive while the exact
    // multiplicand becomes -1. k_hi=u32::MAX, k_lo_a=u32::MAX, and
    // k_lo_b=(1<<30)-5 make the multiplier offset - 5, so the exact index is 5.
    let index = Expr::arith(
        ArithOp::Add,
        Expr::arith(ArithOp::Mul, before_scale, multiplier),
        i64_value(offset),
    );
    let body = vec![
        Stmt::Let {
            var: v(0),
            value: index,
        },
        checked_bounds(0, CompareOp::Lt, i64_value(0)),
        checked_bounds(
            0,
            CompareOp::Ge,
            Expr::ExtentOf {
                buffer: "data".into(),
                axis: 0,
            },
        ),
        Stmt::Store {
            target: buf("out", lit(0)),
            value: Expr::load(
                buf("data", var(0)),
                AccessWidth::W1,
                radix_kir::AlignFact::Element,
            ),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        },
    ];

    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let program = program(
            &target,
            vec![
                Param::Scalar {
                    name: "x".into(),
                    ty: ScalarType::I64.into(),
                },
                Param::Scalar {
                    name: "y".into(),
                    ty: ScalarType::I64.into(),
                },
                Param::Scalar {
                    name: "p".into(),
                    ty: ScalarType::U32.into(),
                },
                Param::Scalar {
                    name: "q".into(),
                    ty: ScalarType::U32.into(),
                },
                Param::Scalar {
                    name: "k_hi".into(),
                    ty: ScalarType::U32.into(),
                },
                Param::Scalar {
                    name: "k_lo_a".into(),
                    ty: ScalarType::U32.into(),
                },
                Param::Scalar {
                    name: "k_lo_b".into(),
                    ty: ScalarType::U32.into(),
                },
                Param::buffer("data", ScalarType::I64, Access::Read),
                Param::buffer("out", ScalarType::I64, Access::Write),
            ],
            body.clone(),
        );
        assert!(
            needs_wide(&program),
            "{}: x*y can overflow before the negative multiplicand is scaled back into bounds",
            target.id
        );
    }
}

#[test]
fn wide_carrier_is_required_only_when_signed_word_results_escape_the_landing() {
    use radix_kir::ir::{ArithOp, StorePolicy};

    let plain_landing = wide_test_program(add_one(), ScalarType::I64, StorePolicy::Trapping);
    assert!(!needs_wide(&plain_landing));

    let chained = wide_test_program(
        Expr::arith(ArithOp::Div, add_one(), i64_value(2)),
        ScalarType::I64,
        StorePolicy::Trapping,
    );
    assert!(needs_wide(&chained));

    let saturated = wide_test_program(add_one(), ScalarType::I64, StorePolicy::Saturating);
    assert!(needs_wide(&saturated));

    let u64_landing = wide_test_program(add_one(), ScalarType::U64, StorePolicy::Trapping);
    assert!(needs_wide(&u64_landing));

    let assigned_u64 = program(
        &Target::cranelift(),
        vec![Param::Scalar {
            name: "a".into(),
            ty: ScalarType::I64.into(),
        }],
        vec![
            Stmt::Var {
                var: v(2),
                ty: ScalarType::U64.into(),
            },
            Stmt::Assign {
                var: v(2),
                value: add_one(),
            },
        ],
    );
    assert!(needs_wide(&assigned_u64));
}

#[test]
fn an_i64_product_outside_index_calculation_still_requires_a_wide_carrier() {
    use radix_kir::ir::ArithOp;

    let product = Expr::arith(ArithOp::Mul, Expr::ScalarOf("a".into()), i64_value(2));
    let chained = Expr::arith(ArithOp::Div, product, i64_value(3));
    assert!(needs_wide(&wide_test_program(
        chained,
        ScalarType::I64,
        radix_kir::ir::StorePolicy::Trapping,
    )));
}

#[test]
fn an_aliased_lane_quotient_times_its_stride_needs_no_wide_carrier() {
    use radix_kir::ir::{ArithOp, Axis, StorePolicy};

    let target = Target::metal();
    let stride = as_i64(Expr::ExtentOf {
        buffer: "data".into(),
        axis: 1,
    });
    let lane = as_i64(Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            Expr::GroupId(Axis::X),
            Expr::GroupSize(Axis::X),
        ),
        Expr::ThreadId(Axis::X),
    ));
    let program = program_with_launch(
        &target,
        vec![
            Param::buffer("data", ScalarType::I64, Access::Read),
            Param::buffer("out", ScalarType::I64, Access::Write),
        ],
        vec![
            Stmt::Let {
                var: v(2),
                value: stride,
            },
            Stmt::Let {
                var: v(0),
                value: Expr::arith(ArithOp::Div, lane, var(2)),
            },
            Stmt::Let {
                var: v(1),
                value: var(0),
            },
            Stmt::Store {
                target: buf("out", Expr::arith(ArithOp::Mul, var(1), var(2))),
                value: i64_value(0),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            },
        ],
        radix_kir::Launch::linear(
            radix_kir::Size::lit(radix_kir::program::INDEX_LIMIT),
            radix_kir::Size::lit(1),
        ),
    );

    assert!(!needs_wide(&program));
}

#[test]
fn carrier_admission_accounts_for_let_assignments_and_launch_ranges() {
    use radix_kir::ir::{ArithOp, Axis, Constant, StorePolicy};

    let target = Target::cranelift();
    let params = vec![
        Param::Scalar {
            name: "a".into(),
            ty: ScalarType::I64.into(),
        },
        Param::buffer("out", ScalarType::I64, Access::Write),
    ];
    let arithmetic = add_one();
    let through_let = program(
        &target,
        params.clone(),
        vec![
            Stmt::Let {
                var: v(0),
                value: arithmetic.clone(),
            },
            Stmt::Store {
                target: buf("out", lit(0)),
                value: var(0),
                width: AccessWidth::W1,
                policy: StorePolicy::Trapping,
                align: radix_kir::AlignFact::Element,
            },
        ],
    );
    assert!(!needs_wide(&through_let));

    let accumulator = program(
        &target,
        params.clone(),
        vec![
            Stmt::Var {
                var: v(1),
                ty: ScalarType::I64.into(),
            },
            Stmt::Assign {
                var: v(1),
                value: Expr::arith(ArithOp::Add, var(1), Expr::ScalarOf("a".into())),
            },
        ],
    );
    assert!(!needs_wide(&accumulator));

    let masked = Expr::arith(
        ArithOp::Add,
        Expr::arith(ArithOp::BitAnd, Expr::ScalarOf("a".into()), i64_value(0xff)),
        i64_value(1),
    );
    let mask_program = program(
        &target,
        params.clone(),
        vec![Stmt::Store {
            target: buf("out", lit(0)),
            value: masked,
            width: AccessWidth::W1,
            policy: StorePolicy::Trapping,
            align: radix_kir::AlignFact::Element,
        }],
    );
    assert!(!needs_wide(&mask_program));

    let lane_plus_one = Expr::arith(
        ArithOp::Add,
        Expr::ThreadId(Axis::X),
        Expr::Const(Constant::Int {
            ty: ScalarType::I64,
            value: 1,
        }),
    );
    let lane = program(
        &target,
        params,
        vec![Stmt::Store {
            target: buf("out", lit(0)),
            value: lane_plus_one,
            width: AccessWidth::W1,
            policy: StorePolicy::Trapping,
            align: radix_kir::AlignFact::Element,
        }],
    );
    assert!(!needs_wide(&lane));

    let signed_index = Expr::arith(ArithOp::Add, Expr::ScalarOf("a".into()), i64_value(1));
    let signed_index_program = program(
        &target,
        vec![
            Param::Scalar {
                name: "a".into(),
                ty: ScalarType::I64.into(),
            },
            Param::buffer("out", ScalarType::I64, Access::Write),
        ],
        vec![Stmt::Store {
            target: buf("out", signed_index),
            value: i64_value(0),
            width: AccessWidth::W1,
            policy: StorePolicy::Trapping,
            align: radix_kir::AlignFact::Element,
        }],
    );
    assert!(needs_wide(&signed_index_program));
}

#[test]
fn reports_wide_integer_carrier_missing_on_every_current_target() {
    use radix_kir::ir::ArithOp;
    let chained = wide_test_program(
        Expr::arith(ArithOp::Div, add_one(), i64_value(2)),
        ScalarType::I64,
        radix_kir::ir::StorePolicy::Trapping,
    );
    for target in [
        Target::cranelift(),
        Target::metal(),
        Target::amdgcn_gfx942(),
        Target::nvptx_sm80(),
    ] {
        let report = capability::report(&chained, &target);
        assert!(
            report
                .missing
                .iter()
                .any(|r| r.feature == Feature::WideIntegerCarrier),
            "{}: {}",
            target.id,
            report.render()
        );
    }
}

#[test]
fn u32_products_can_land_in_i64_but_not_u64_without_a_wide_carrier() {
    use radix_kir::ir::{ArithOp, StorePolicy};
    let product = Expr::arith(
        ArithOp::Mul,
        Expr::ScalarOf("left".into()),
        Expr::ScalarOf("right".into()),
    );
    let params = vec![
        Param::Scalar {
            name: "left".into(),
            ty: ScalarType::U32.into(),
        },
        Param::Scalar {
            name: "right".into(),
            ty: ScalarType::U32.into(),
        },
        Param::buffer("out", ScalarType::I64, Access::Write),
    ];
    let target = Target::cranelift();
    let i64_product = program(
        &target,
        params,
        vec![Stmt::Store {
            target: buf("out", lit(0)),
            value: product,
            width: AccessWidth::W1,
            policy: StorePolicy::Trapping,
            align: radix_kir::AlignFact::Element,
        }],
    );
    assert!(!needs_wide(&i64_product));

    let product = Expr::arith(
        ArithOp::Mul,
        Expr::ScalarOf("left".into()),
        Expr::ScalarOf("right".into()),
    );
    let indexed_product = program(
        &target,
        vec![
            Param::Scalar {
                name: "left".into(),
                ty: ScalarType::U32.into(),
            },
            Param::Scalar {
                name: "right".into(),
                ty: ScalarType::U32.into(),
            },
            Param::buffer("out", ScalarType::I64, Access::Write),
        ],
        vec![Stmt::Store {
            target: buf("out", product),
            value: i64_value(0),
            width: AccessWidth::W1,
            policy: StorePolicy::Trapping,
            align: radix_kir::AlignFact::Element,
        }],
    );
    // The printer's checked index-address path handles a direct u32 product.
    assert!(!needs_wide(&indexed_product));

    let product = Expr::arith(
        ArithOp::Mul,
        Expr::ScalarOf("left".into()),
        Expr::ScalarOf("right".into()),
    );
    let params = vec![
        Param::Scalar {
            name: "left".into(),
            ty: ScalarType::U32.into(),
        },
        Param::Scalar {
            name: "right".into(),
            ty: ScalarType::U32.into(),
        },
        Param::buffer("out", ScalarType::U64, Access::Write),
    ];
    let program = program(
        &target,
        params,
        vec![Stmt::Store {
            target: buf("out", lit(0)),
            value: product,
            width: AccessWidth::W1,
            policy: StorePolicy::Trapping,
            align: radix_kir::AlignFact::Element,
        }],
    );
    assert!(needs_wide(&program));
}

#[test]
fn let_bound_trapping_conversion_preserves_u32_product_landing() {
    use radix_kir::ir::{ArithOp, Rounding, StorePolicy};

    let target = Target::metal();
    let converted_product = |policy| {
        program(
            &target,
            vec![
                Param::Scalar {
                    name: "left".into(),
                    ty: ScalarType::U32.into(),
                },
                Param::Scalar {
                    name: "right".into(),
                    ty: ScalarType::U32.into(),
                },
                Param::buffer("out", ScalarType::I64, Access::Write),
            ],
            vec![
                Stmt::Let {
                    var: v(0),
                    value: Expr::arith(
                        ArithOp::Mul,
                        Expr::ScalarOf("left".into()),
                        Expr::ScalarOf("right".into()),
                    ),
                },
                Stmt::Let {
                    var: v(1),
                    value: Expr::Convert {
                        value: Box::new(var(0)),
                        to: ScalarType::I64,
                        policy,
                        rounding: Rounding::NearestEven,
                    },
                },
                Stmt::Store {
                    target: buf("out", lit(0)),
                    value: var(1),
                    width: AccessWidth::W1,
                    policy: StorePolicy::Trapping,
                    align: radix_kir::AlignFact::Element,
                },
            ],
        )
    };

    assert!(!needs_wide(&converted_product(StorePolicy::Trapping)));
    assert!(needs_wide(&converted_product(StorePolicy::Wrapping)));
}

#[test]
fn chained_u32_products_use_checked_index_admission_only_for_index_uses() {
    use radix_kir::ir::{ArithOp, StorePolicy};

    let target = Target::metal();
    let params = || {
        vec![
            Param::Scalar {
                name: "left".into(),
                ty: ScalarType::U32.into(),
            },
            Param::Scalar {
                name: "right".into(),
                ty: ScalarType::U32.into(),
            },
            Param::buffer("out", ScalarType::U32, Access::Write),
            Param::buffer("sink", ScalarType::U32, Access::Write),
        ]
    };
    let body = |also_store_product: bool| {
        let mut body = vec![
            Stmt::Let {
                var: v(0),
                value: Expr::arith(
                    ArithOp::Mul,
                    Expr::ScalarOf("left".into()),
                    Expr::ScalarOf("right".into()),
                ),
            },
            Stmt::Let {
                var: v(1),
                value: Expr::arith(ArithOp::Add, var(0), lit(0)),
            },
            Stmt::Store {
                target: buf("out", var(1)),
                value: lit(0),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            },
        ];
        if also_store_product {
            body.push(Stmt::Store {
                target: buf("sink", lit(0)),
                value: var(0),
                width: AccessWidth::W1,
                policy: StorePolicy::Saturating,
                align: radix_kir::AlignFact::Element,
            });
        }
        body
    };

    assert!(!needs_wide(&program(&target, params(), body(false))));
    assert!(needs_wide(&program(&target, params(), body(true))));

    let divided_index = program(
        &target,
        vec![
            Param::Scalar {
                name: "left".into(),
                ty: ScalarType::U32.into(),
            },
            Param::Scalar {
                name: "right".into(),
                ty: ScalarType::U32.into(),
            },
            Param::buffer("out", ScalarType::U32, Access::Write),
        ],
        vec![
            Stmt::Let {
                var: v(0),
                value: Expr::arith(
                    ArithOp::Mul,
                    Expr::ScalarOf("left".into()),
                    Expr::ScalarOf("right".into()),
                ),
            },
            Stmt::Let {
                var: v(1),
                value: Expr::arith(ArithOp::Div, var(0), lit(2)),
            },
            Stmt::Store {
                target: buf("out", var(1)),
                value: lit(0),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            },
        ],
    );
    assert!(needs_wide(&divided_index));
}

#[test]
fn guarded_u32_products_are_index_admitted_only_when_they_supply_an_index() {
    use radix_kir::build::expr::lit_u32;
    use radix_kir::ir::{ArithOp, CompareOp, StorePolicy};

    let target = Target::metal();
    let product = || {
        Expr::arith(
            ArithOp::Mul,
            Expr::ScalarOf("left".into()),
            Expr::ScalarOf("right".into()),
        )
    };
    let build_program = |use_as_index: bool| {
        let selected = if use_as_index { var(3) } else { lit_u32(0) };
        program(
            &target,
            vec![
                Param::Scalar {
                    name: "left".into(),
                    ty: ScalarType::U32.into(),
                },
                Param::Scalar {
                    name: "right".into(),
                    ty: ScalarType::U32.into(),
                },
                Param::Scalar {
                    name: "limit".into(),
                    ty: ScalarType::U32.into(),
                },
                Param::buffer("out", ScalarType::U32, Access::Write),
            ],
            vec![
                Stmt::Let {
                    var: v(0),
                    value: product(),
                },
                Stmt::Let {
                    var: v(3),
                    value: var(0),
                },
                Stmt::Let {
                    var: v(1),
                    value: Expr::compare(
                        CompareOp::Lt,
                        if use_as_index { var(0) } else { product() },
                        Expr::ScalarOf("limit".into()),
                    ),
                },
                Stmt::Let {
                    var: v(2),
                    value: Expr::Select {
                        cond: Box::new(var(1)),
                        then: Box::new(selected),
                        otherwise: Box::new(lit_u32(0)),
                    },
                },
                Stmt::Store {
                    target: buf("out", var(2)),
                    value: lit(0),
                    width: AccessWidth::W1,
                    policy: StorePolicy::Plain,
                    align: radix_kir::AlignFact::Element,
                },
            ],
        )
    };

    assert!(!needs_wide(&build_program(true)));
    assert!(needs_wide(&build_program(false)));

    let params = || {
        vec![
            Param::Scalar {
                name: "left".into(),
                ty: ScalarType::U32.into(),
            },
            Param::Scalar {
                name: "right".into(),
                ty: ScalarType::U32.into(),
            },
            Param::Scalar {
                name: "limit".into(),
                ty: ScalarType::U32.into(),
            },
            Param::buffer("out", ScalarType::U32, Access::Write),
        ]
    };
    let direct_index = program(
        &target,
        params(),
        vec![
            Stmt::Let {
                var: v(0),
                value: product(),
            },
            Stmt::Store {
                target: buf(
                    "out",
                    Expr::Select {
                        cond: Box::new(Expr::compare(
                            CompareOp::Lt,
                            var(0),
                            Expr::ScalarOf("limit".into()),
                        )),
                        then: Box::new(var(0)),
                        otherwise: Box::new(lit_u32(0)),
                    },
                ),
                value: lit(0),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            },
        ],
    );
    assert!(!needs_wide(&direct_index));

    let predicate_only = program(
        &target,
        params(),
        vec![
            Stmt::Let {
                var: v(0),
                value: product(),
            },
            Stmt::Let {
                var: v(1),
                value: Expr::compare(CompareOp::Lt, var(0), Expr::ScalarOf("limit".into())),
            },
            Stmt::Store {
                target: buf(
                    "out",
                    Expr::Select {
                        cond: Box::new(var(1)),
                        then: Box::new(lit_u32(0)),
                        otherwise: Box::new(lit_u32(1)),
                    },
                ),
                value: lit(0),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            },
        ],
    );
    assert!(needs_wide(&predicate_only));
}

#[test]
fn a_u32_product_needs_the_unsigned_wide_carrier_only_where_the_target_has_one() {
    use radix_kir::ir::{ArithOp, StorePolicy};
    let product = || {
        Expr::arith(
            ArithOp::Mul,
            Expr::ScalarOf("left".into()),
            Expr::ScalarOf("right".into()),
        )
    };
    let params = || {
        vec![
            Param::Scalar {
                name: "left".into(),
                ty: ScalarType::U32.into(),
            },
            Param::Scalar {
                name: "right".into(),
                ty: ScalarType::U32.into(),
            },
            Param::buffer("out", ScalarType::U32, Access::Write),
        ]
    };
    let saturating = |target: &Target| {
        program(
            target,
            params(),
            vec![Stmt::Store {
                target: buf("out", lit(0)),
                value: product(),
                width: AccessWidth::W1,
                policy: StorePolicy::Saturating,
                align: radix_kir::AlignFact::Element,
            }],
        )
    };
    let metal = Target::metal();
    let metal_report = capability::report(&saturating(&metal), &metal);
    assert!(
        !metal_report
            .missing
            .iter()
            .any(|r| r.feature == Feature::WideUnsignedCarrier),
        "{}",
        metal_report.render()
    );
    let cranelift = Target::cranelift();
    let cranelift_report = capability::report(&saturating(&cranelift), &cranelift);
    assert!(
        cranelift_report
            .missing
            .iter()
            .any(|r| r.feature == Feature::WideUnsignedCarrier),
        "{}",
        cranelift_report.render()
    );
}

#[test]
fn checked_index_assign_with_interleaved_guards_admits_rem_extent_product() {
    use radix_kir::build::expr::{convert, group_size_x, group_x, thread_x};
    use radix_kir::ir::{ArithOp, CompareOp, StorePolicy};

    let lane = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            convert(group_x(), ScalarType::U64),
            convert(group_size_x(), ScalarType::U64),
        ),
        convert(thread_x(), ScalarType::U64),
    );
    let rem_extent_mul = Expr::arith(
        ArithOp::Mul,
        Expr::arith(
            ArithOp::Rem,
            as_i64(lane),
            as_i64(Expr::ExtentOf {
                buffer: "b2".into(),
                axis: 1,
            }),
        ),
        as_i64(Expr::ExtentOf {
            buffer: "b1".into(),
            axis: 1,
        }),
    );
    let index_expr = Expr::arith(
        ArithOp::Add,
        rem_extent_mul,
        as_i64(Expr::ScalarOf("offset".into())),
    );
    let build = |reassigned: bool| {
        let mut body = vec![
            Stmt::Var {
                var: v(0),
                ty: ScalarType::I64.into(),
            },
            Stmt::Var {
                var: v(2),
                ty: ScalarType::I64.into(),
            },
        ];
        if reassigned {
            body.push(Stmt::Assign {
                var: v(2),
                value: i64_value(0),
            });
        }
        body.extend([
            Stmt::Assign {
                var: v(0),
                value: i64_value(0),
            },
            Stmt::Let {
                var: v(1),
                value: index_expr.clone(),
            },
            Stmt::Assign {
                var: v(2),
                value: var(1),
            },
            checked_bounds(0, CompareOp::Lt, i64_value(0)),
            checked_bounds(0, CompareOp::Ge, i64_value(1600)),
            checked_bounds(2, CompareOp::Lt, i64_value(0)),
            checked_bounds(
                2,
                CompareOp::Ge,
                Expr::arith(
                    ArithOp::Mul,
                    as_i64(Expr::ExtentOf {
                        buffer: "b1".into(),
                        axis: 0,
                    }),
                    as_i64(Expr::ExtentOf {
                        buffer: "b1".into(),
                        axis: 1,
                    }),
                ),
            ),
            Stmt::Store {
                target: buf("b2", lit(0)),
                value: Expr::load(
                    buf("b1", var(2)),
                    AccessWidth::W1,
                    radix_kir::AlignFact::Element,
                ),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            },
        ]);
        body
    };
    let params = || {
        vec![
            Param::Scalar {
                name: "offset".into(),
                ty: ScalarType::I32.into(),
            },
            Param::buffer("b1", ScalarType::I64, Access::Read),
            Param::buffer("b2", ScalarType::I64, Access::Write),
            Param::Extent {
                buffer: "b1".into(),
                axis: 0,
            },
            Param::Extent {
                buffer: "b1".into(),
                axis: 1,
            },
            Param::Extent {
                buffer: "b2".into(),
                axis: 1,
            },
        ]
    };

    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let admitted = program(&target, params(), build(false));
        assert!(
            !needs_wide(&admitted),
            "{}: single-assignment checked index with interleaved bounds guards must not require wide carrier",
            target.id
        );
        let refused = program(&target, params(), build(true));
        assert!(
            needs_wide(&refused),
            "{}: multiply-assigned checked index must still require wide carrier",
            target.id
        );
    }
}

#[test]
fn guarded_lane_quotient_times_i32_scalar_needs_no_wide_integer_carrier() {
    use radix_kir::build::expr;
    use radix_kir::ir::{ArithOp, Axis, CompareOp, StorePolicy, VarId};
    let lane = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Mul,
            expr::convert(Expr::GroupId(Axis::X), ScalarType::U64),
            expr::convert(Expr::GroupSize(Axis::X), ScalarType::U64),
        ),
        expr::convert(Expr::ThreadId(Axis::X), ScalarType::U64),
    );
    let extent_0 = Expr::ExtentOf {
        buffer: "b1".into(),
        axis: 0,
    };
    let extent_1 = Expr::ExtentOf {
        buffer: "b1".into(),
        axis: 1,
    };
    let extent_product = Expr::arith(ArithOp::Mul, extent_0, extent_1.clone());
    let lane_i64 = expr::convert(lane.clone(), ScalarType::I64);
    let row = Expr::arith(ArithOp::Div, lane_i64, extent_1);
    let n = expr::convert(Expr::ScalarOf("n".into()), ScalarType::I64);
    let product = Expr::arith(ArithOp::Mul, row, n);
    // Use the product in a subsequent addition (not a direct Store/Convert
    // landing) so admission depends on `Facts` proving the guarded lane
    // quotient times `i32` stays within `i64`.
    let body = vec![Stmt::If {
        cond: Expr::compare(CompareOp::Ge, lane, extent_product),
        then_block: vec![Stmt::Return],
        else_block: vec![
            Stmt::Let {
                var: VarId(1),
                value: product,
            },
            Stmt::Store {
                target: buf("b2", lit(0)),
                value: expr::convert_with(
                    Expr::arith(ArithOp::Add, var(1), lit(1)),
                    ScalarType::I32,
                    StorePolicy::Trapping,
                    radix_kir::ir::Rounding::NearestEven,
                ),
                width: AccessWidth::W1,
                policy: StorePolicy::Trapping,
                align: radix_kir::AlignFact::Element,
            },
        ],
    }];
    let params = vec![
        Param::Scalar {
            name: "n".into(),
            ty: ScalarType::I32.into(),
        },
        Param::buffer("b1", ScalarType::F32, Access::Read),
        Param::buffer("b2", ScalarType::I32, Access::Write),
        Param::Extent {
            buffer: "b1".into(),
            axis: 0,
        },
        Param::Extent {
            buffer: "b1".into(),
            axis: 1,
        },
    ];
    for target in [Target::cranelift(), Target::metal(), Target::nvptx_sm80()] {
        let p = program(&target, params.clone(), body.clone());
        assert!(
            !needs_wide(&p),
            "{}: guarded lane quotient * i32 scalar fits in i64 and must not require wide carrier",
            target.id
        );
    }
}

/// The same `[E, R, K]` offset written as a sum of scaled axis terms,
/// `e * R * K + r * K + j` over counted lanes: each axis product is bounded by
/// the axes it does not cover, so every term is admitted, and wrapping the
/// admitted terms is still admitted.
#[test]
fn rank3_sum_of_products_offset_wraps_every_admitted_term() {
    use radix_kir::ir::ArithOp;
    use radix_kir::range::Facts;

    let extent = |axis: u8| Expr::ExtentOf {
        buffer: "w".into(),
        axis,
    };
    let index = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Add,
            Expr::arith(
                ArithOp::Mul,
                Expr::arith(ArithOp::Mul, var(2), extent(1)),
                extent(2),
            ),
            Expr::arith(ArithOp::Mul, var(1), extent(2)),
        ),
        var(0),
    );
    // `e` (var(2)), `r` (var(1)) and `j` (var(0)) are lanes over their axes.
    let store = |index: Expr| Stmt::Store {
        target: buf("w", index),
        value: Expr::u32(0),
        width: AccessWidth::W1,
        policy: radix_kir::ir::StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    };
    let looped = |wrapped: Expr| {
        vec![Stmt::For {
            var: v(2),
            from: i64_value(0),
            to: extent(0),
            step: radix_kir::Size::lit(1),
            law: None,
            body: vec![Stmt::For {
                var: v(1),
                from: i64_value(0),
                to: extent(1),
                step: radix_kir::Size::lit(1),
                law: None,
                body: vec![Stmt::For {
                    var: v(0),
                    from: i64_value(0),
                    to: extent(2),
                    step: radix_kir::Size::lit(1),
                    law: None,
                    body: vec![store(wrapped)],
                }],
            }],
        }]
    };
    let params = vec![Param::buffer("w", ScalarType::U32, Access::Write)];
    let mut facts = Facts::analyze(&looped(index.clone()), &params, None);
    let sites = radix_kir::proven_index_wrap_sites(&index, &mut facts);
    assert_eq!(
        sites,
        vec![
            Vec::<usize>::new(),
            vec![0],
            vec![0, 0],
            vec![0, 0, 0],
            vec![0, 1],
        ],
        "every term of a sum-of-products rank-3 offset is wrapped"
    );

    let unwrapped = program(&Target::cranelift(), params.clone(), looped(index.clone()));
    assert!(
        !needs_wide(&unwrapped),
        "a counted-lane sum-of-products rank-3 offset is exact in the signed word"
    );
    let mut wrapped = index;
    wrap_at_paths(&mut wrapped, &sites);
    let wrapped = program(&Target::cranelift(), params, looped(wrapped));
    assert!(
        !needs_wide(&wrapped),
        "a proven sum-of-products rank-3 offset must not require a wide integer carrier"
    );
}

/// `w[e, r, j]` with `e` loaded at run time and guarded over `E`: the index
/// is bounds-checked rather than proven, and the same sum-of-products terms
/// must still be admitted by the checked-index rule.
#[test]
fn a_checked_rank3_sum_of_products_offset_needs_no_wide_carrier() {
    use radix_kir::ir::ArithOp;
    use radix_kir::ir::CompareOp;

    let extent = |axis: u8| Expr::ExtentOf {
        buffer: "data".into(),
        axis,
    };
    let index = Expr::arith(
        ArithOp::Add,
        Expr::arith(
            ArithOp::Add,
            Expr::arith(
                ArithOp::Mul,
                Expr::arith(ArithOp::Mul, var(9), extent(1)),
                extent(2),
            ),
            Expr::arith(ArithOp::Mul, var(1), extent(2)),
        ),
        var(0),
    );
    let params = vec![
        Param::buffer("data", ScalarType::I64, Access::Read),
        Param::buffer("out", ScalarType::I64, Access::Write),
    ];
    let body = vec![
        Stmt::Let {
            var: v(9),
            value: Expr::load(
                buf("data", lit(0)),
                AccessWidth::W1,
                radix_kir::AlignFact::Element,
            ),
        },
        checked_bounds(9, CompareOp::Lt, i64_value(0)),
        checked_bounds(9, CompareOp::Ge, extent(0)),
        Stmt::For {
            var: v(1),
            from: i64_value(0),
            to: extent(1),
            step: radix_kir::Size::lit(1),
            law: None,
            body: vec![Stmt::For {
                var: v(0),
                from: i64_value(0),
                to: extent(2),
                step: radix_kir::Size::lit(1),
                law: None,
                body: vec![
                    Stmt::Let {
                        var: v(3),
                        value: index.clone(),
                    },
                    checked_bounds(3, CompareOp::Lt, i64_value(0)),
                    checked_bounds(
                        3,
                        CompareOp::Ge,
                        Expr::arith(
                            ArithOp::Mul,
                            Expr::arith(ArithOp::Mul, extent(0), extent(1)),
                            extent(2),
                        ),
                    ),
                    Stmt::Store {
                        target: buf("out", lit(0)),
                        value: Expr::load(
                            buf("data", var(3)),
                            AccessWidth::W1,
                            radix_kir::AlignFact::Element,
                        ),
                        width: AccessWidth::W1,
                        policy: radix_kir::ir::StorePolicy::Plain,
                        align: radix_kir::AlignFact::Element,
                    },
                ],
            }],
        },
    ];
    let checked = program(&Target::cranelift(), params, body);
    assert!(
        !needs_wide(&checked),
        "a bounds-checked sum-of-products rank-3 offset needs no wide integer carrier"
    );
}

/// The `fill_weights` lane value `e * R * K + r * K + j + 1` with `e` loaded at
/// run time and guarded over `E`: the value feeds a defaulting `u32` conversion
/// instead of a buffer index, so no landing or checked-index rule covers its
/// products and their intervals alone must fit the signed word.
#[test]
fn a_runtime_loaded_rank3_lane_value_needs_no_wide_carrier() {
    use radix_kir::ir::{ArithOp, CompareOp, Rounding, StorePolicy};

    let extent = |axis: u8| Expr::ExtentOf {
        buffer: "data".into(),
        axis,
    };
    // `(e * R) * K`, the leading product of the `fill_weights` value; the last
    // two axes scale it once each, so only disjoint extents bound it.
    let value = |outer: u8| {
        Expr::arith(
            ArithOp::Add,
            Expr::arith(
                ArithOp::Add,
                Expr::arith(
                    ArithOp::Add,
                    Expr::arith(
                        ArithOp::Mul,
                        Expr::arith(ArithOp::Mul, var(9), extent(1)),
                        extent(outer),
                    ),
                    Expr::arith(ArithOp::Mul, var(1), extent(2)),
                ),
                var(0),
            ),
            i64_value(1),
        )
    };
    let params = vec![
        Param::buffer("data", ScalarType::I64, Access::Read),
        Param::buffer("out", ScalarType::U32, Access::Write),
    ];
    // `bind` the value, then `value > u32::MAX ? 0 : value ↦ u32`, exactly the
    // select the lane lowering emits for a runtime conversion with a default.
    let defaulting_store = |value: Expr| -> Vec<Stmt> {
        vec![
            Stmt::Let {
                var: v(9),
                value: Expr::load(
                    buf("data", lit(0)),
                    AccessWidth::W1,
                    radix_kir::AlignFact::Element,
                ),
            },
            checked_bounds(9, CompareOp::Lt, i64_value(0)),
            checked_bounds(9, CompareOp::Ge, extent(0)),
            Stmt::For {
                var: v(1),
                from: i64_value(0),
                to: extent(1),
                step: radix_kir::Size::lit(1),
                law: None,
                body: vec![Stmt::For {
                    var: v(0),
                    from: i64_value(0),
                    to: extent(2),
                    step: radix_kir::Size::lit(1),
                    law: None,
                    body: vec![
                        Stmt::Let { var: v(4), value },
                        Stmt::Let {
                            var: v(5),
                            value: Expr::compare(
                                CompareOp::Gt,
                                var(4),
                                i64_value(i128::from(u32::MAX)),
                            ),
                        },
                        Stmt::Store {
                            target: buf("out", lit(0)),
                            value: Expr::Select {
                                cond: Box::new(var(5)),
                                then: Box::new(Expr::u32(0)),
                                otherwise: Box::new(Expr::Convert {
                                    value: Box::new(var(4)),
                                    to: ScalarType::U32,
                                    policy: StorePolicy::Plain,
                                    rounding: Rounding::NearestEven,
                                }),
                            },
                            width: AccessWidth::W1,
                            policy: StorePolicy::Plain,
                            align: radix_kir::AlignFact::Element,
                        },
                    ],
                }],
            },
        ]
    };

    let admitted = program(
        &Target::cranelift(),
        params.clone(),
        defaulting_store(value(2)),
    );
    assert!(
        !needs_wide(&admitted),
        "a run-time-loaded rank-3 lane value needs no wide integer carrier"
    );

    // The repeated axis is not an extent the row-major value is disjoint from,
    // so the same product stays unproven and keeps its refusal.
    let repeated = program(&Target::cranelift(), params, defaulting_store(value(1)));
    assert!(
        needs_wide(&repeated),
        "a product over one repeated axis must still require a wide integer carrier"
    );
}
