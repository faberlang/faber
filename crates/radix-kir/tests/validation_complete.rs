//! Accepting and refusing examples for types, lane ownership and pinned ABI.
use crate::common::*;
use radix_kir::build::{KernelBuilder, ProgramBuilder, expr};
use radix_kir::fold::{Domain, Fold, FoldOp, FoldOrder, FoldScope};
use radix_kir::ir::{
    ArithOp, AtomicOp, Constant, MemoryOrder, Rounding, Scope, StorePolicy, UnaryOp,
};
use radix_kir::param::{Access, AlignFact};
use radix_kir::program::{KernelDomain, PrivateArray, SharedArray};
use radix_kir::types::{AccessWidth, VectorWidth};
use radix_kir::validate::{ValidationError, validate};
use radix_kir::{Expr, KernelTier, Launch, Param, Program, ScalarType, Size, Stmt, Target, Type};

fn errors(p: &Program) -> Vec<ValidationError> {
    validate(p, &Target::metal()).expect_err("must refuse")
}
fn accepts(p: &Program) {
    validate(p, &Target::metal()).unwrap_or_else(|e| panic!("{e:#?}"));
}
fn typed(body: Vec<Stmt>) -> Program {
    program(&Target::metal(), io_params(), body)
}
fn rejects_type(body: Vec<Stmt>) {
    let e = errors(&typed(body));
    assert!(
        e.iter()
            .any(|e| matches!(e, ValidationError::TypeChecking { .. })),
        "{e:#?}"
    );
}
fn bind(value: Expr) -> Stmt {
    Stmt::Let { var: v(0), value }
}
fn convert(value: Expr, to: ScalarType) -> Expr {
    Expr::Convert {
        value: Box::new(value),
        to,
        policy: StorePolicy::Plain,
        rounding: Rounding::NearestEven,
    }
}

#[test]
fn let_inference_survives_aliases_and_rejects_bad_uses() {
    accepts(&typed(vec![
        bind(Expr::f32(2.0)),
        Stmt::Let {
            var: v(1),
            value: var(0),
        },
        store_f32("out", thread_x(), add(var(1), Expr::f32(3.0))),
    ]));
    rejects_type(vec![bind(Expr::f32(2.0)), bind(add(var(0), lit(1)))]);
    rejects_type(vec![bind(lit(2)), store_f32("out", lit(0), var(0))]);
    accepts(&typed(vec![
        bind(lit(2)),
        store_f32("out", lit(0), convert(var(0), ScalarType::F32)),
    ]));
}

#[test]
fn arithmetic_refusals_name_the_operation_and_both_inferred_operand_types() {
    let target = Target::metal();
    let mut kernel = KernelBuilder::new("typed_aliases");
    let float = kernel.bind(expr::lit_f32(1.0));
    let integer = kernel.bind(expr::lit_u32(1));
    kernel.bind(expr::sub(float, integer));
    let mut builder = ProgramBuilder::new("typed_aliases", &target, KernelTier::Default);
    builder.stage(kernel.finish(), Launch::linear(Size::lit(32), Size::lit(1)));
    let errors = validate(&builder.build(), &target).expect_err("different operand domains");
    assert_eq!(
        errors,
        vec![ValidationError::TypeChecking {
            kernel: "typed_aliases".into(),
            context: "sub".into(),
            reason: "incompatible operand domains: f32 and u32".into(),
        }],
    );
    assert_eq!(
        errors[0].to_string(),
        "kernel `typed_aliases`: type-checking sub: incompatible operand domains: f32 and u32",
    );
}

#[test]
fn condition_select_and_mutable_local_types_are_checked() {
    accepts(&typed(vec![
        Stmt::Var {
            var: v(0),
            ty: ScalarType::F32.into(),
        },
        Stmt::Assign {
            var: v(0),
            value: Expr::f32(1.0),
        },
        Stmt::If {
            cond: eq(lit(0), lit(0)),
            then_block: vec![store_f32("out", lit(0), var(0))],
            else_block: vec![],
        },
    ]));
    rejects_type(vec![
        Stmt::Var {
            var: v(0),
            ty: ScalarType::F32.into(),
        },
        Stmt::Assign {
            var: v(0),
            value: lit(1),
        },
    ]);
    rejects_type(vec![Stmt::If {
        cond: lit(1),
        then_block: vec![],
        else_block: vec![],
    }]);
    rejects_type(vec![bind(Expr::Select {
        cond: Box::new(eq(lit(0), lit(0))),
        then: Box::new(lit(0)),
        otherwise: Box::new(Expr::f32(0.0)),
    })]);
    accepts(&typed(vec![bind(Expr::Select {
        cond: Box::new(eq(lit(0), lit(0))),
        then: Box::new(lit(0)),
        otherwise: Box::new(lit(1)),
    })]));
}

#[test]
fn integer_arithmetic_is_exact_and_raw_bits_stay_in_their_domain() {
    let bits = || {
        Expr::Const(Constant::Int {
            ty: ScalarType::B8,
            value: 7,
        })
    };
    accepts(&typed(vec![bind(Expr::arith(
        ArithOp::BitAnd,
        bits(),
        bits(),
    ))]));
    accepts(&typed(vec![bind(Expr::arith(
        ArithOp::Shl,
        bits(),
        lit(2),
    ))]));
    accepts(&typed(vec![bind(Expr::arith(
        ArithOp::BitAnd,
        lit(3),
        lit(1),
    ))]));
    accepts(&typed(vec![bind(add(
        Expr::Const(Constant::Int {
            ty: ScalarType::U8,
            value: 255,
        }),
        lit(1),
    ))]));
    rejects_type(vec![bind(add(bits(), bits()))]);
    rejects_type(vec![bind(convert(bits(), ScalarType::U8))]);
    rejects_type(vec![bind(Expr::Unary(UnaryOp::Not, Box::new(lit(1))))]);
    rejects_type(vec![bind(Expr::Const(Constant::Float {
        ty: ScalarType::U32,
        value: 1.0,
    }))]);
    rejects_type(vec![bind(Expr::Const(Constant::Int {
        ty: ScalarType::F32,
        value: 1,
    }))]);
}

#[test]
fn memory_width_index_and_access_modes_are_checked() {
    let wide = || Expr::load(buf("in", lit(0)), AccessWidth::W4, AlignFact::Element);
    accepts(&typed(vec![Stmt::Store {
        target: buf("out", lit(0)),
        value: wide(),
        width: AccessWidth::W4,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    }]));
    rejects_type(vec![Stmt::Store {
        target: buf("out", lit(0)),
        value: Expr::f32(1.0),
        width: AccessWidth::W4,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    }]);
    rejects_type(vec![bind(load_f32("in", Expr::f32(0.0)))]);
    rejects_type(vec![store_f32("in", lit(0), Expr::f32(1.0))]);
    rejects_type(vec![bind(load_f32("out", lit(0)))]);
    accepts(&typed(vec![bind(Expr::Extract {
        vector: Box::new(wide()),
        lane: 3,
    })]));
    rejects_type(vec![bind(Expr::Extract {
        vector: Box::new(wide()),
        lane: 4,
    })]);
    accepts(&typed(vec![bind(Expr::Dot {
        a: Box::new(wide()),
        b: Box::new(wide()),
        width: AccessWidth::W4,
        order: radix_kir::ir::DotOrder::Target,
    })]));
    rejects_type(vec![bind(Expr::Dot {
        a: Box::new(wide()),
        b: Box::new(wide()),
        width: AccessWidth::W2,
        order: radix_kir::ir::DotOrder::Target,
    })]);
}

#[test]
fn bf16_loads_widen_and_math_checks_arity_and_precision() {
    let p = program(
        &Target::metal(),
        vec![
            Param::buffer("in", ScalarType::Bf16, Access::Read),
            Param::buffer("out", ScalarType::F32, Access::Write),
        ],
        vec![store_f32(
            "out",
            lit(0),
            add(load_f32("in", lit(0)), Expr::f32(1.0)),
        )],
    );
    accepts(&p);
    accepts(&typed(vec![bind(Expr::math(
        radix_kir::ir::MathFn::Pow,
        vec![Expr::f32(2.0), Expr::f32(3.0)],
    ))]));
    rejects_type(vec![bind(Expr::math(
        radix_kir::ir::MathFn::Pow,
        vec![Expr::f32(2.0)],
    ))]);
    rejects_type(vec![bind(Expr::math(
        radix_kir::ir::MathFn::Sqrt,
        vec![lit(2)],
    ))]);
    rejects_type(vec![bind(Expr::Fma(
        Box::new(Expr::f32(1.0)),
        Box::new(lit(2)),
        Box::new(Expr::f32(3.0)),
    ))]);
    rejects_type(vec![bind(Expr::Const(Constant::Float {
        ty: ScalarType::Bf16,
        value: 1.0,
    }))]);
}

#[test]
fn loop_and_fold_bindings_have_types() {
    let for_body = |from| Stmt::For {
        var: v(0),
        from,
        to: lit(4),
        step: Size::lit(1),
        law: None,
        body: vec![bind(add(var(0), lit(1)))],
    };
    // Use a distinct Let id inside the loop.
    let mut good = for_body(lit(0));
    if let Stmt::For { body, .. } = &mut good {
        body[0] = Stmt::Let {
            var: v(1),
            value: add(var(0), lit(1)),
        };
    }
    accepts(&typed(vec![good]));
    rejects_type(vec![for_body(Expr::f32(0.0))]);
    let fold = |elem| {
        Stmt::Fold(Fold {
            op: FoldOp::Sum,
            ty: ScalarType::F32,
            domain: Domain {
                index: v(1),
                count: Size::lit(4),
                elem: Box::new(elem),
            },
            scope: FoldScope::Serial,
            order: FoldOrder::defined(4),
            result: v(0),
        })
    };
    accepts(&typed(vec![
        fold(load_f32("in", var(1))),
        store_f32("out", lit(0), var(0)),
    ]));
    rejects_type(vec![fold(var(1))]);
}

fn lane(body: Vec<Stmt>, groups: u64) -> Program {
    let mut p = program_with_launch(
        &Target::metal(),
        io_params(),
        body,
        Launch::linear(Size::lit(64), Size::lit(groups)),
    );
    kernel_mut(&mut p.stages[0]).domain = KernelDomain::Lane;
    p
}
fn global() -> Expr {
    add(
        expr::mul(group_x(), expr::group_size(radix_kir::ir::Axis::X)),
        thread_x(),
    )
}
fn owns(p: &Program) -> bool {
    errors(p)
        .iter()
        .any(|e| matches!(e, ValidationError::StoreOwnership { .. }))
}

#[test]
fn lane_stores_require_injective_indexes_and_let_aliases_preserve_the_proof() {
    accepts(&lane(vec![store_f32("out", thread_x(), Expr::f32(1.0))], 1));
    accepts(&lane(
        vec![bind(global()), store_f32("out", var(0), Expr::f32(1.0))],
        4,
    ));
    assert!(owns(&lane(
        vec![store_f32("out", lit(0), Expr::f32(1.0))],
        1
    )));
    assert!(owns(&lane(
        vec![store_f32("out", thread_x(), Expr::f32(1.0))],
        4
    )));
    assert!(owns(&lane(
        vec![store_f32(
            "out",
            expr::div(global(), lit(2)),
            Expr::f32(1.0)
        )],
        4
    )));
    // Cooperative recipes are not incorrectly subjected to a lane proof.
    accepts(&typed(vec![store_f32("out", lit(0), Expr::f32(1.0))]));
}

#[test]
fn stripe_widths_prevent_vector_and_cross_statement_races() {
    let vector = Expr::load(buf("in", lit(0)), AccessWidth::W4, AlignFact::Element);
    let store = |index| Stmt::Store {
        target: buf("out", index),
        value: vector.clone(),
        width: AccessWidth::W4,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    };
    accepts(&lane(vec![store(expr::mul(global(), lit(4)))], 4));
    assert!(owns(&lane(vec![store(global())], 4)));
    assert!(owns(&lane(
        vec![
            store_f32("out", global(), Expr::f32(0.0)),
            store_f32("out", add(global(), lit(1)), Expr::f32(1.0))
        ],
        4
    )));
    assert!(owns(&lane(
        vec![
            store_f32("out", global(), Expr::f32(0.0)),
            store_f32("out", expr::mul(global(), lit(2)), Expr::f32(1.0))
        ],
        4
    )));
    accepts(&lane(
        vec![
            store_f32("out", expr::mul(global(), lit(2)), Expr::f32(0.0)),
            store_f32(
                "out",
                add(expr::mul(global(), lit(2)), lit(1)),
                Expr::f32(1.0),
            ),
        ],
        4,
    ));
}

#[test]
fn private_and_shared_spaces_have_distinct_ownership_laws() {
    let mut p = lane(
        vec![Stmt::Store {
            target: expr::private_at("p", lit(0)),
            value: Expr::f32(1.0),
            width: AccessWidth::W1,
            policy: StorePolicy::Plain,
            align: radix_kir::AlignFact::Element,
        }],
        4,
    );
    kernel_mut(&mut p.stages[0]).private.push(PrivateArray {
        name: "p".into(),
        elem: ScalarType::F32.into(),
        len: Size::lit(1),
        max_len: None,
        init: None,
    });
    accepts(&p);
    kernel_mut(&mut p.stages[0]).shared.push(SharedArray {
        name: "s".into(),
        elem: ScalarType::F32.into(),
        len: Size::lit(64),
        stride: None,
        max_len: None,
    });
    kernel_mut(&mut p.stages[0]).body = vec![Stmt::Store {
        target: expr::shared_at("s", thread_x()),
        value: Expr::f32(1.0),
        width: AccessWidth::W1,
        policy: StorePolicy::Plain,
        align: radix_kir::AlignFact::Element,
    }];
    accepts(&p);
    if let Stmt::Store { target, .. } = &mut kernel_mut(&mut p.stages[0]).body[0] {
        *target = expr::shared_at("s", lit(0));
    }
    assert!(owns(&p));
}

fn atomic(ty: ScalarType, op: AtomicOp) -> Program {
    let mut p = program(
        &Target::metal(),
        vec![Param::buffer("out", ty, Access::ReadWrite)],
        vec![Stmt::Atomic {
            op,
            target: buf("out", lit(0)),
            value: if ty.is_float() {
                Expr::f32(1.0)
            } else {
                lit(1)
            },
            expected: None,
            scope: Scope::Device,
            order: MemoryOrder::Relaxed,
            result: Some(v(0)),
        }],
    );
    kernel_mut(&mut p.stages[0]).domain = KernelDomain::Lane;
    p
}
#[test]
fn atomics_are_exempt_but_float_accumulation_needs_relaxed() {
    accepts(&atomic(ScalarType::U32, AtomicOp::Add));
    accepts(&atomic(ScalarType::F32, AtomicOp::Exchange));
    let mut p = atomic(ScalarType::F32, AtomicOp::Add);
    assert!(
        errors(&p)
            .iter()
            .any(|e| matches!(e, ValidationError::FloatAtomicTier { .. }))
    );
    for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
        p.tier = tier;
        accepts(&p);
    }
    p.determinism = radix_kir::Determinism::Deterministic;
    assert!(
        errors(&p)
            .iter()
            .any(|e| matches!(e, ValidationError::NondeterministicAtomic { .. }))
    );
    let mut bad = atomic(ScalarType::U32, AtomicOp::Add);
    if let Stmt::Atomic { value, .. } = &mut kernel_mut(&mut bad.stages[0]).body[0] {
        *value = Expr::f32(1.0);
    }
    assert!(
        errors(&bad)
            .iter()
            .any(|e| matches!(e, ValidationError::TypeChecking { .. }))
    );
}

#[test]
fn pinned_signature_refuses_reorder_missing_extra_type_and_space_changes() {
    let mut k = KernelBuilder::new("abi");
    k.param(Param::buffer("in", ScalarType::F32, Access::Read));
    k.param(Param::Scalar {
        name: "n".into(),
        ty: ScalarType::U32.into(),
    });
    k.signature(vec![
        Param::buffer("in", ScalarType::F32, Access::Read),
        Param::Scalar {
            name: "n".into(),
            ty: ScalarType::U32.into(),
        },
    ]);
    let mut b = ProgramBuilder::new("abi", &Target::metal(), KernelTier::Default);
    b.stage(k.finish(), Launch::linear(Size::lit(64), Size::lit(1)));
    let p = b.build();
    accepts(&p);
    let mut variants = vec![p.clone(); 5];
    kernel_mut(&mut variants[0].stages[0]).params.swap(0, 1);
    kernel_mut(&mut variants[1].stages[0]).params.pop();
    kernel_mut(&mut variants[2].stages[0])
        .params
        .push(Param::Range {
            name: "extra".into(),
        });
    kernel_mut(&mut variants[3].stages[0]).params[1] = Param::Scalar {
        name: "n".into(),
        ty: Type::Vector {
            elem: ScalarType::U32,
            width: VectorWidth::W2,
        },
    };
    kernel_mut(&mut variants[4].stages[0]).params[1] =
        Param::buffer("n", ScalarType::U32, Access::Read);
    for bad in variants {
        assert!(
            errors(&bad)
                .iter()
                .any(|e| matches!(e, ValidationError::ParameterOrder { .. }))
        );
    }
}

#[test]
fn atomic_results_are_typed_and_the_builder_marks_lane_domains() {
    let mut p = atomic(ScalarType::U32, AtomicOp::Exchange);
    kernel_mut(&mut p.stages[0])
        .body
        .push(bind(add(var(0), lit(1))));
    // Atomic results are immutable fresh bindings; use a distinct id.
    if let Stmt::Let { var, .. } = &mut kernel_mut(&mut p.stages[0]).body[1] {
        *var = v(1);
    }
    accepts(&p);
    kernel_mut(&mut p.stages[0]).body[1] = Stmt::Let {
        var: v(1),
        value: add(var(0), Expr::f32(1.0)),
    };
    assert!(
        errors(&p)
            .iter()
            .any(|e| matches!(e, ValidationError::TypeChecking { .. }))
    );
    let mut k = KernelBuilder::new("lane");
    k.lane_domain();
    assert_eq!(k.finish().domain, KernelDomain::Lane);
}

#[test]
fn a_range_is_a_two_word_window_and_packed_access_refuses_by_name() {
    // A range value is the runtime's [first, end) window: a two-lane u32
    // vector whose lanes read as u32.
    let window = || Expr::RangeOf("window".into());
    let lane = |lane| Expr::Extract {
        vector: Box::new(window()),
        lane,
    };
    let with_range = |body| {
        let mut params = io_params();
        params.push(Param::Range {
            name: "window".into(),
        });
        program(&Target::metal(), params, body)
    };
    accepts(&with_range(vec![
        bind(add(lane(0), lane(1))),
        store_f32("out", lit(0), convert(var(0), ScalarType::F32)),
    ]));
    // The whole window is not a scalar.
    let e = errors(&with_range(vec![bind(add(window(), lit(1)))]));
    assert!(
        e.iter()
            .any(|e| matches!(e, ValidationError::TypeChecking { .. })),
        "{e:#?}"
    );
    let p = program(
        &Target::metal(),
        vec![Param::Buffer {
            name: "packed".into(),
            elem: radix_kir::ElemType::Packed(radix_kir::types::Packed { bits: 4, block: 32 }),
            access: Access::Read,
            align: AlignFact::Element,
        }],
        vec![bind(load_f32("packed", lit(0)))],
    );
    assert!(errors(&p).iter().any(|e| matches!(e,ValidationError::TypeChecking {reason,..} if reason.contains("not implemented"))));
}

#[test]
fn scan_and_fragment_operand_types_are_checked() {
    use radix_kir::fragment::{FragId, FragShape, FragmentSpec};
    use radix_kir::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
    let scan = |elem| {
        Stmt::Scan(Scan {
            op: ScanOp::Sum,
            total: ScanTotal::Inclusive,
            domain: Domain {
                count: Size::lit(4),
                index: v(1),
                elem: Box::new(elem),
            },
            order: ScanOrder::Blocked {
                block: Size::lit(4),
                carry_order: radix_kir::fold::SlotOrder::Ascending,
            },
            output: buf("out", var(1)),
        })
    };
    accepts(&typed(vec![scan(load_f32("in", var(1)))]));
    rejects_type(vec![scan(var(1))]);
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 8, n: 8, k: 8 },
    };
    accepts(&typed(vec![Stmt::FragFill {
        frag: FragId(0),
        spec,
        value: Expr::f32(0.0),
    }]));
    rejects_type(vec![Stmt::FragFill {
        frag: FragId(0),
        spec,
        value: lit(0),
    }]);
    rejects_type(vec![Stmt::FragLoad {
        frag: FragId(0),
        spec,
        from: buf("in", lit(0)),
        pitch: Expr::f32(8.0),
        transpose: false,
    }]);
}

#[test]
fn a_scan_element_that_does_not_type_is_reported_once() {
    use radix_kir::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
    // `u32 + f32` is one fault in the element expression.
    let body = vec![Stmt::Scan(Scan {
        op: ScanOp::Sum,
        total: ScanTotal::Inclusive,
        domain: Domain {
            count: Size::lit(4),
            index: v(1),
            elem: Box::new(radix_kir::build::expr::add(lit(1), Expr::f32(1.0))),
        },
        order: ScanOrder::Blocked {
            block: Size::lit(4),
            carry_order: radix_kir::fold::SlotOrder::Ascending,
        },
        output: buf("out", var(1)),
    })];
    let typing: Vec<_> = errors(&typed(body))
        .into_iter()
        .filter(|e| matches!(e, ValidationError::TypeChecking { context, .. } if context == "add"))
        .collect();
    assert_eq!(typing.len(), 1, "{typing:#?}");
}

#[test]
fn ownership_does_not_guess_at_loop_indexes_or_multidimensional_launches() {
    let loop_body = |index| Stmt::For {
        var: v(0),
        from: lit(0),
        to: lit(8),
        step: Size::lit(1),
        law: None,
        body: vec![store_f32("out", index, Expr::f32(1.0))],
    };
    // Repeated writes by one lane to its own cell are still owned.
    accepts(&lane(vec![loop_body(global())], 4));
    assert!(owns(&lane(vec![loop_body(add(global(), var(0)))], 4)));
    let mut p = lane(vec![store_f32("out", global(), Expr::f32(1.0))], 4);
    p.stages[0].launch.grid[1] = Size::lit(2);
    assert!(owns(&p));
}

/// The window's `first`: lane 0 of the `window` range.
fn window_first() -> Expr {
    Expr::Extract {
        vector: Box::new(Expr::RangeOf("window".into())),
        lane: 0,
    }
}

fn window_param() -> Param {
    Param::Range {
        name: "window".into(),
    }
}

#[test]
fn stage_spans_are_checked_and_cooperative_splits_are_asserted() {
    use radix_kir::{OwnedWrite, StageSpan, WriteTarget};
    // A cooperative unit kernel: workgroup `first + group` stores its slot.
    let unit_store = || store_f32("out", add(window_first(), group_x()), Expr::f32(1.0));
    let span_program = |span: StageSpan, launch: Launch, with_range: bool, body: Vec<Stmt>| {
        let mut params = io_params();
        if with_range {
            params.push(window_param());
        }
        let mut p = program_with_launch(&Target::metal(), params, body, launch);
        p.stages[0].span = span;
        p
    };
    let split = |target: WriteTarget| StageSpan::SplitWorkgroups {
        range: "window".into(),
        workgroups_per_unit: 1,
        owned: vec![OwnedWrite {
            target,
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(4),
            total_bytes: Size::lit(32),
        }],
        reads: Vec::new(),
    };
    let out = || WriteTarget::Buffer("out".into());
    let linear = || Launch::linear(Size::lit(64), Size::lit(8));
    // A well-formed cooperative split passes and is reported as asserted.
    let report = validate(
        &span_program(split(out()), linear(), true, vec![unit_store()]),
        &Target::metal(),
    )
    .unwrap();
    assert_eq!(report.asserted.len(), 1, "{report:?}");
    assert!(report.render().contains("asserted, not proven"));
    // Cooperative splits assert their stated mirrored ownership too.
    let mut mirrored = span_program(split(out()), linear(), true, vec![unit_store()]);
    let StageSpan::SplitWorkgroups { owned, .. } = &mut mirrored.stages[0].span else {
        unreachable!();
    };
    owned[0].order = radix_kir::UnitOrder::Mirrored;
    accepts(&mirrored);
    assert!(radix_kir::dump::dump(&mirrored).contains("mirrored"));
    let span_error = |p: &Program, needle: &str| {
        assert!(
            errors(p).iter().any(|e| matches!(e, ValidationError::StageSpan { reason, .. } if reason.contains(needle))),
            "{needle}: {:#?}",
            errors(p)
        );
    };
    let tiled = StageSpan::SplitWorkgroupsTiled {
        range: "window".into(),
        workgroups_per_unit: 1,
        tile: radix_kir::WriteTile {
            rows: 4,
            columns: 2,
            stride_bytes: Size::lit(20),
        },
        owned: vec![OwnedWrite {
            target: out(),
            order: radix_kir::UnitOrder::Ascending,
            bytes_per_unit: Size::lit(16),
            total_bytes: Size::lit(160),
        }],
        reads: Vec::new(),
    };
    let mut p = span_program(tiled, linear(), true, vec![unit_store()]);
    accepts(&p);
    assert!(radix_kir::dump::dump(&p).contains("split-workgroups-tiled"));
    let StageSpan::SplitWorkgroupsTiled { owned, .. } = &mut p.stages[0].span else {
        unreachable!()
    };
    owned[0].order = radix_kir::UnitOrder::Mirrored;
    span_error(&p, "tiled writes must be ascending");
    let StageSpan::SplitWorkgroupsTiled { owned, tile, .. } = &mut p.stages[0].span else {
        unreachable!()
    };
    owned[0].order = radix_kir::UnitOrder::Ascending;
    tile.columns = 0;
    span_error(&p, "zero tiled rows or columns");
    span_error(
        &span_program(split(out()), linear(), false, vec![unit_store()]),
        "not a parameter",
    );
    span_error(
        &span_program(
            split(WriteTarget::Scratch("partials".into())),
            linear(),
            true,
            vec![unit_store()],
        ),
        "not a buffer or scratch",
    );
    let planar = Launch {
        workgroup: [Size::lit(8), Size::lit(8), Size::lit(1)],
        grid: [Size::lit(1), Size::lit(1), Size::lit(1)],
    };
    span_error(
        &span_program(split(out()), planar, true, vec![unit_store()]),
        "linear launch",
    );
    // A split whose kernel ignores its window, or never stores what it
    // claims to own, is refused rather than asserted.
    let ignores_window = store_f32("out", group_x(), Expr::f32(1.0));
    span_error(
        &span_program(split(out()), linear(), true, vec![ignores_window]),
        "never reads its window",
    );
    span_error(
        &span_program(split(out()), linear(), true, vec![]),
        "never stored to",
    );
    // A buffer the kernel may write must be owned, or a split leaves it stale.
    let mut extra = span_program(split(out()), linear(), true, vec![unit_store()]);
    kernel_mut(&mut extra.stages[0]).params.push(Param::buffer(
        "aux",
        ScalarType::F32,
        Access::Write,
    ));
    let extra_kernel = kernel_mut(&mut extra.stages[0]);
    extra_kernel.signature = extra_kernel.params.clone();
    span_error(&extra, "`aux` may be written but is not an owned write");
    // Replicate and first need nothing.
    accepts(&span_program(StageSpan::Replicate, linear(), false, vec![]));
}

/// Six straight-line stores, one per column of a lane's own row, prove one
/// six-wide stripe; an index past the row is refused rather than widening it.
#[test]
fn lane_splits_own_six_straight_line_stores_into_its_own_row() {
    use radix_kir::{WriteTarget, lane_stripes};
    let columns = || {
        (0..6)
            .map(|k| {
                store_f32(
                    "out",
                    add(expr::mul(thread_x(), lit(6)), lit(k)),
                    Expr::f32(1.0),
                )
            })
            .collect::<Vec<_>>()
    };
    let row = lane(columns(), 1);
    accepts(&row);
    assert_eq!(
        lane_stripes(&row.stages[0]),
        Ok(vec![(WriteTarget::Buffer("out".into()), 6)]),
    );
    let mut past = columns();
    past.push(store_f32(
        "out",
        add(expr::mul(thread_x(), lit(6)), lit(6)),
        Expr::f32(1.0),
    ));
    let past_row = lane(past, 1);
    assert!(
        owns(&past_row),
        "an index at the end of the row is not in the stripe"
    );
    assert!(lane_stripes(&past_row.stages[0]).is_err());
}

/// A lane split proves each lane's stripe over the window: a store at the
/// window's `first` plus the grid position is owned, one at the bare grid
/// position is not, and the owned bytes per lane are the stripe's.
#[test]
fn lane_splits_own_the_window_offset_stripe_they_state() {
    use radix_kir::{OwnedWrite, StageSpan, WriteTarget};
    let split = |index: Expr, bytes: u64| {
        let mut params = io_params();
        params.push(window_param());
        let mut p = program_with_launch(
            &Target::metal(),
            params,
            vec![store_f32("out", index, Expr::f32(1.0))],
            Launch::linear(Size::lit(64), Size::lit(4)),
        );
        kernel_mut(&mut p.stages[0]).domain = KernelDomain::Lane;
        p.stages[0].span = StageSpan::SplitLanes {
            range: "window".into(),
            lanes: Size::lit(256),
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("out".into()),
                order: radix_kir::UnitOrder::Ascending,
                bytes_per_unit: Size::lit(bytes),
                total_bytes: Size::lit(256 * bytes),
            }],
            reads: Vec::new(),
        };
        p
    };
    accepts(&split(add(window_first(), global()), 4));
    accepts(&split(expr::mul(add(window_first(), global()), lit(2)), 8));
    // The bare grid position writes the first partition's slots everywhere.
    let bare = errors(&split(global(), 4));
    assert!(
        bare.iter().any(|e| matches!(e, ValidationError::StoreOwnership { reason, .. } if reason.contains("window's first"))),
        "{bare:#?}"
    );
    // The stated bytes per lane must be the stripe's.
    let wrong = errors(&split(add(window_first(), global()), 8));
    assert!(
        wrong.iter().any(|e| matches!(e, ValidationError::StageSpan { reason, .. } if reason.contains("bytes per lane"))),
        "{wrong:#?}"
    );
    let mut mirrored = split(add(window_first(), global()), 4);
    let StageSpan::SplitLanes { owned, .. } = &mut mirrored.stages[0].span else {
        unreachable!();
    };
    owned[0].order = radix_kir::UnitOrder::Mirrored;
    let mirrored_errors = errors(&mirrored);
    assert!(
        mirrored_errors.iter().any(|error| matches!(error, ValidationError::StageSpan { reason, .. } if reason.contains("mirrored") && reason.contains("lane stripe"))),
        "{mirrored_errors:#?}"
    );
}

#[test]
fn owned_write_order_defaults_to_ascending_in_older_json() {
    let write = radix_kir::OwnedWrite {
        target: radix_kir::WriteTarget::Buffer("out".into()),
        order: radix_kir::UnitOrder::Ascending,
        bytes_per_unit: Size::lit(4),
        total_bytes: Size::lit(32),
    };
    let mut json = serde_json::to_value(&write).unwrap();
    let serde_json::Value::Object(ref mut fields) = json else {
        panic!("owned write must serialize as an object");
    };
    fields.remove("order");
    let decoded: radix_kir::OwnedWrite = serde_json::from_value(json).unwrap();
    assert_eq!(decoded.order, radix_kir::UnitOrder::Ascending);
}

/// The lane a spanned lane lowering states: the window's `first` and the
/// grid position, each widened to `u64` so the product cannot wrap at 2^32
/// lanes, bound once and copied into the local the store indexes by. Each
/// widening keeps its value, and a variable assigned exactly once is its value
/// in the scopes that assignment dominates, so the store is the window stripe.
#[test]
fn a_lane_built_of_widened_words_and_copied_into_a_local_is_a_window_stripe() {
    use radix_kir::{OwnedWrite, StageSpan, WriteTarget};
    let wide = |value: Expr| convert(value, ScalarType::U64);
    let split = |body: Vec<Stmt>| {
        let mut params = io_params();
        params.push(window_param());
        let mut p = program_with_launch(
            &Target::metal(),
            params,
            body,
            Launch::linear(Size::lit(64), Size::lit(4)),
        );
        kernel_mut(&mut p.stages[0]).domain = KernelDomain::Lane;
        p.stages[0].span = StageSpan::SplitLanes {
            range: "window".into(),
            lanes: Size::lit(256),
            owned: vec![OwnedWrite {
                target: WriteTarget::Buffer("out".into()),
                order: radix_kir::UnitOrder::Ascending,
                bytes_per_unit: Size::lit(4),
                total_bytes: Size::lit(1024),
            }],
            reads: Vec::new(),
        };
        p
    };
    let widened = vec![
        Stmt::Let {
            var: v(0),
            value: wide(window_first()),
        },
        Stmt::Let {
            var: v(1),
            value: add(
                expr::mul(
                    wide(group_x()),
                    wide(expr::group_size(radix_kir::ir::Axis::X)),
                ),
                wide(thread_x()),
            ),
        },
        Stmt::Let {
            var: v(2),
            value: add(var(0), var(1)),
        },
    ];
    let with_store = |index: Expr, prelude: Vec<Stmt>| {
        let mut body = widened.clone();
        body.extend(prelude);
        body.push(store_f32("out", index, Expr::f32(1.0)));
        split(body)
    };
    // The lane itself, and the lane copied into a mutable local that is
    // assigned once (the lane binder of a lane region).
    accepts(&with_store(var(2), vec![]));
    accepts(&with_store(
        convert(var(3), ScalarType::I64),
        vec![
            Stmt::Var {
                var: v(3),
                ty: Type::Scalar(ScalarType::U64),
            },
            Stmt::Assign {
                var: v(3),
                value: var(2),
            },
        ],
    ));
    // A local assigned twice is not one value.
    let twice = errors(&with_store(
        convert(var(3), ScalarType::I64),
        vec![
            Stmt::Var {
                var: v(3),
                ty: Type::Scalar(ScalarType::U64),
            },
            Stmt::Assign {
                var: v(3),
                value: var(2),
            },
            Stmt::Assign {
                var: v(3),
                value: add(
                    var(2),
                    Expr::Const(radix_kir::ir::Constant::Int {
                        ty: ScalarType::U64,
                        value: 1,
                    }),
                ),
            },
        ],
    ));
    assert!(
        twice
            .iter()
            .any(|e| matches!(e, ValidationError::StoreOwnership { .. })),
        "{twice:#?}"
    );
    // The stripes are what a split states per lane.
    let program = with_store(var(2), vec![]);
    let stripes = radix_kir::lane_stripes(&program.stages[0]).expect("a proven stripe");
    assert_eq!(stripes, vec![(WriteTarget::Buffer("out".into()), 1)]);
}

/// Table guard: a lane cooperative writer the ownership law does not cover
/// yet reports its store-ownership reason with the `_not_yet` suffix, so the
/// rendered refusal names the gap.
#[test]
fn lane_not_yet_ownership_reasons_carry_the_not_yet_suffix() {
    use radix_kir::fragment::FragId;
    use radix_kir::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
    let scan = Stmt::Scan(Scan {
        op: ScanOp::Sum,
        total: ScanTotal::Inclusive,
        domain: Domain {
            count: Size::lit(4),
            index: v(1),
            elem: Box::new(load_f32("in", var(1))),
        },
        order: ScanOrder::Blocked {
            block: Size::lit(4),
            carry_order: radix_kir::fold::SlotOrder::Ascending,
        },
        output: buf("out", var(1)),
    });
    let frag = Stmt::FragStore {
        frag: FragId(2),
        to: buf("out", var(1)),
        pitch: lit(8),
        epilogue: None,
    };
    let found = errors(&lane(vec![scan, frag], 1));
    let reasons: Vec<&str> = found
        .iter()
        .filter_map(|error| match error {
            ValidationError::StoreOwnership { reason, .. } => Some(*reason),
            _ => None,
        })
        .collect();
    for reason in [
        "cooperative scan ownership in a lane kernel is not implemented_not_yet",
        "fragment store ownership in a lane kernel is not implemented_not_yet",
    ] {
        assert!(reasons.contains(&reason), "{reason}: {reasons:?}");
    }
}
