//! Each implemented validator rule, refusing and accepting.

use crate::common;

use common::*;
use radix_kir::build::ProgramBuilder;
use radix_kir::fold::{FoldOp, FoldOrder, FoldScope};
use radix_kir::fragment::{FragId, FragShape, FragmentSpec};
use radix_kir::ir::{AtomicOp, CompareOp, FaultRecord, MemoryOrder, Scope, StorePolicy};
use radix_kir::param::Access;
use radix_kir::program::{PrivateArray, SharedArray};
use radix_kir::types::AccessWidth;
use radix_kir::uniformity::Uniformity;
use radix_kir::validate::{Check, ControlHazard, ValidationError, validate};
use radix_kir::{
    Determinism, Expr, Launch, Param, Program, ScalarType, Size, SizeError, Stmt, Target,
};
use radix_syntax::KernelTier;

fn metal() -> Target {
    Target::metal()
}

fn errors_of(program: &radix_kir::Program, target: &Target) -> Vec<ValidationError> {
    validate(program, target).expect_err("expected a refusal")
}

fn ok(program: &radix_kir::Program, target: &Target) {
    validate(program, target).unwrap_or_else(|errors| panic!("expected valid: {errors:#?}"));
}

fn barrier_hazard(errors: &[ValidationError]) -> Option<ControlHazard> {
    errors.iter().find_map(|e| match e {
        ValidationError::BarrierNotUniform { hazard, .. } => Some(*hazard),
        _ => None,
    })
}

fn varying_branch(then_block: Vec<Stmt>) -> Stmt {
    Stmt::If {
        cond: lt(thread_x(), lit(4)),
        then_block,
        else_block: vec![],
    }
}

// ---- report -------------------------------------------------------------------

#[test]
fn completed_checks_are_reported_as_passed() {
    let t = metal();
    let report = validate(&program(&t, io_params(), vec![]), &t).unwrap();
    assert_eq!(report.not_run, []);
    for check in [
        Check::TypeChecking,
        Check::StoreOwnership,
        Check::ParameterOrder,
    ] {
        assert!(report.passed.contains(&check));
        assert!(
            !report
                .render()
                .contains(&format!("not run: {}", check.name()))
        );
    }
}

#[test]
fn a_program_for_another_target_is_refused() {
    let program = program(&metal(), io_params(), vec![]);
    let errors = errors_of(&program, &Target::wgsl());
    assert!(matches!(errors[0], ValidationError::TargetMismatch { .. }));
}

// ---- barrier uniformity and exits ---------------------------------------------

#[test]
fn barrier_at_top_level_and_under_uniform_branch_is_accepted() {
    let t = metal();
    ok(&program(&t, io_params(), vec![Stmt::Barrier]), &t);
    let uniform = Stmt::If {
        cond: eq(group_x(), lit(0)),
        then_block: vec![Stmt::Barrier],
        else_block: vec![],
    };
    ok(&program(&t, io_params(), vec![uniform]), &t);
}

#[test]
fn barrier_under_a_varying_branch_is_refused() {
    let t = metal();
    let errors = errors_of(
        &program(&t, io_params(), vec![varying_branch(vec![Stmt::Barrier])]),
        &t,
    );
    assert_eq!(
        barrier_hazard(&errors),
        Some(ControlHazard::NonUniformControl(Uniformity::Varying))
    );
}

#[test]
fn barrier_after_a_return_under_varying_control_is_refused() {
    let t = metal();
    let body = vec![varying_branch(vec![Stmt::Return]), Stmt::Barrier];
    let errors = errors_of(&program(&t, io_params(), body), &t);
    assert_eq!(
        barrier_hazard(&errors),
        Some(ControlHazard::AfterDivergentExit)
    );
}

#[test]
fn uniform_early_return_before_a_barrier_is_accepted() {
    let t = metal();
    let surplus = Stmt::If {
        cond: Expr::compare(CompareOp::Ge, group_x(), Expr::ScalarOf("groups".into())),
        then_block: vec![Stmt::Return],
        else_block: vec![],
    };
    let mut params = io_params();
    params.push(Param::Scalar {
        name: "groups".into(),
        ty: ScalarType::U32.into(),
    });
    ok(&program(&t, params, vec![surplus, Stmt::Barrier]), &t);
}

#[test]
fn a_reachable_fault_counts_like_a_return() {
    let t = metal();
    let fault = FaultRecord {
        code: 7,
        detail: None,
    };
    let body = vec![
        varying_branch(vec![Stmt::Fault(fault.clone())]),
        Stmt::Barrier,
    ];
    let errors = errors_of(&program(&t, io_params(), body), &t);
    assert_eq!(
        barrier_hazard(&errors),
        Some(ControlHazard::AfterDivergentExit)
    );
    // A uniform fault is a uniform exit.
    let uniform = Stmt::If {
        cond: eq(group_x(), lit(9)),
        then_block: vec![Stmt::Fault(fault)],
        else_block: vec![],
    };
    ok(&program(&t, io_params(), vec![uniform, Stmt::Barrier]), &t);
}

#[test]
fn barrier_in_a_loop_with_a_varying_break_is_refused_and_with_a_uniform_break_accepted() {
    let t = metal();
    let make = |cond| Stmt::Loop {
        body: vec![
            Stmt::Barrier,
            Stmt::If {
                cond,
                then_block: vec![Stmt::Break],
                else_block: vec![],
            },
        ],
    };
    let bad = errors_of(
        &program(
            &t,
            io_params(),
            vec![make(Expr::compare(CompareOp::Ge, thread_x(), lit(2)))],
        ),
        &t,
    );
    assert_eq!(
        barrier_hazard(&bad),
        Some(ControlHazard::NonUniformControl(Uniformity::Varying))
    );
    ok(
        &program(
            &t,
            io_params(),
            vec![make(Expr::compare(CompareOp::Ge, group_x(), lit(2)))],
        ),
        &t,
    );
}

#[test]
fn barrier_in_a_counted_loop_needs_uniform_bounds() {
    let t = metal();
    let make = |from| Stmt::For {
        var: v(1),
        from,
        to: lit(8),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::Barrier],
    };
    errors_of(&program(&t, io_params(), vec![make(thread_x())]), &t);
    ok(&program(&t, io_params(), vec![make(lit(0))]), &t);
}

#[test]
fn workgroup_fold_is_cooperative_like_a_barrier() {
    let t = metal();
    let f = |scope| {
        fold(
            FoldOp::Max,
            ScalarType::F32,
            scope,
            FoldOrder::defined(128),
            (3, 4),
            Size::lit(256),
            load_f32("in", var(4)),
        )
    };
    let errors = errors_of(
        &program(
            &t,
            io_params(),
            vec![varying_branch(vec![f(FoldScope::Workgroup)])],
        ),
        &t,
    );
    assert!(barrier_hazard(&errors).is_some());
    // A workgroup-uniform branch may contain the cooperative fold.
    ok(
        &program(
            &t,
            io_params(),
            vec![Stmt::If {
                cond: eq(group_x(), lit(0)),
                then_block: vec![f(FoldScope::Workgroup)],
                else_block: vec![],
            }],
        ),
        &t,
    );
    // A serial fold needs no cooperation.
    ok(
        &program(
            &t,
            io_params(),
            vec![varying_branch(vec![f(FoldScope::Serial)])],
        ),
        &t,
    );
}

#[test]
fn workgroup_fold_result_but_not_subgroup_fold_result_allows_cooperative_branch() {
    let t = metal();
    let make = |scope| {
        vec![
            fold(
                FoldOp::Max,
                ScalarType::F32,
                scope,
                FoldOrder::defined(128),
                (1, 2),
                Size::lit(256),
                load_f32("in", var(2)),
            ),
            Stmt::If {
                cond: eq(var(1), Expr::f32(1.0)),
                then_block: vec![fold(
                    FoldOp::Max,
                    ScalarType::F32,
                    FoldScope::Workgroup,
                    FoldOrder::defined(128),
                    (3, 4),
                    Size::lit(256),
                    load_f32("in", var(4)),
                )],
                else_block: vec![],
            },
        ]
    };
    ok(&program(&t, io_params(), make(FoldScope::Workgroup)), &t);
    assert_eq!(
        barrier_hazard(&errors_of(
            &program(&t, io_params(), make(FoldScope::Subgroup)),
            &t,
        )),
        Some(ControlHazard::NonUniformControl(
            Uniformity::SubgroupUniform
        ))
    );
}

#[test]
fn shared_flag_does_not_make_a_workgroup_fold_branch_uniform() {
    use radix_kir::Place;
    use radix_kir::build::expr::load;

    let t = metal();
    let flag = Place::Shared {
        array: "flag".into(),
        index: Box::new(lit(0)),
    };
    let body = vec![
        Stmt::If {
            cond: eq(thread_x(), lit(0)),
            then_block: vec![Stmt::Store {
                target: flag.clone(),
                value: lit(1),
                width: AccessWidth::W1,
                policy: StorePolicy::Plain,
                align: radix_kir::AlignFact::Element,
            }],
            else_block: vec![],
        },
        Stmt::Barrier,
        Stmt::If {
            cond: eq(load(flag), lit(1)),
            then_block: vec![fold(
                FoldOp::Max,
                ScalarType::F32,
                FoldScope::Workgroup,
                FoldOrder::defined(128),
                (3, 4),
                Size::lit(256),
                load_f32("in", var(4)),
            )],
            else_block: vec![],
        },
    ];
    let mut p = program(&t, io_params(), body);
    let mut array = shared("flag", Size::lit(1), None);
    array.elem = ScalarType::U32.into();
    kernel_mut(&mut p.stages[0]).shared.push(array);
    assert_eq!(
        barrier_hazard(&errors_of(&p, &t)),
        Some(ControlHazard::NonUniformControl(Uniformity::Varying))
    );
}

fn loop_forms(body: Vec<Stmt>) -> Vec<Stmt> {
    vec![
        Stmt::For {
            var: v(1),
            from: lit(0),
            to: lit(8),
            step: Size::lit(1),
            law: None,
            body: body.clone(),
        },
        Stmt::Loop {
            body: [
                body,
                vec![Stmt::If {
                    cond: eq(group_x(), lit(9)),
                    then_block: vec![Stmt::Break],
                    else_block: vec![],
                }],
            ]
            .concat(),
        },
    ]
}

#[test]
fn a_barrier_before_a_divergent_return_in_a_loop_is_refused() {
    // The second trip reaches the barrier with some threads already gone.
    let t = metal();
    for looped in loop_forms(vec![Stmt::Barrier, varying_branch(vec![Stmt::Return])]) {
        let errors = errors_of(&program(&t, io_params(), vec![looped]), &t);
        assert_eq!(
            barrier_hazard(&errors),
            Some(ControlHazard::AfterDivergentExit)
        );
    }
}

#[test]
fn a_cooperative_fold_before_a_divergent_fault_in_a_loop_is_refused() {
    let t = metal();
    let f = fold(
        FoldOp::Max,
        ScalarType::F32,
        FoldScope::Workgroup,
        FoldOrder::defined(32),
        (3, 4),
        Size::lit(64),
        load_f32("in", var(4)),
    );
    let fault = FaultRecord {
        code: 7,
        detail: None,
    };
    for looped in loop_forms(vec![f, varying_branch(vec![Stmt::Fault(fault)])]) {
        let errors = errors_of(&program(&t, io_params(), vec![looped]), &t);
        assert_eq!(
            barrier_hazard(&errors),
            Some(ControlHazard::AfterDivergentExit)
        );
    }
}

#[test]
fn a_uniform_return_after_a_barrier_in_a_loop_is_accepted() {
    let t = metal();
    let uniform_exit = Stmt::If {
        cond: eq(group_x(), lit(9)),
        then_block: vec![Stmt::Return],
        else_block: vec![],
    };
    for looped in loop_forms(vec![Stmt::Barrier, uniform_exit]) {
        ok(&program(&t, io_params(), vec![looped]), &t);
    }
}

fn trapping_params() -> Vec<Param> {
    let mut params = io_params();
    params.push(Param::buffer("narrow", ScalarType::U8, Access::Write));
    params
}

fn trapping_store(value: Expr) -> Stmt {
    Stmt::Store {
        target: buf("narrow", thread_x()),
        value,
        width: AccessWidth::W1,
        policy: StorePolicy::Trapping,
        align: radix_kir::AlignFact::Element,
    }
}

#[test]
fn a_trapping_store_of_a_varying_value_is_a_divergent_exit_before_a_barrier() {
    // A trapping store records a fault and returns: only the lanes whose
    // value does not fit leave.
    let t = metal();
    let body = vec![trapping_store(thread_x()), Stmt::Barrier];
    let errors = errors_of(&program(&t, trapping_params(), body), &t);
    assert_eq!(
        barrier_hazard(&errors),
        Some(ControlHazard::AfterDivergentExit)
    );
}

#[test]
fn a_trapping_store_under_varying_control_is_a_divergent_exit_before_a_barrier() {
    let t = metal();
    let body = vec![
        varying_branch(vec![trapping_store(lit(300))]),
        Stmt::Barrier,
    ];
    let errors = errors_of(&program(&t, trapping_params(), body), &t);
    assert_eq!(
        barrier_hazard(&errors),
        Some(ControlHazard::AfterDivergentExit)
    );
}

#[test]
fn a_trapping_store_in_a_loop_after_a_barrier_is_refused() {
    let t = metal();
    for looped in loop_forms(vec![Stmt::Barrier, trapping_store(thread_x())]) {
        let errors = errors_of(&program(&t, trapping_params(), vec![looped]), &t);
        assert_eq!(
            barrier_hazard(&errors),
            Some(ControlHazard::AfterDivergentExit)
        );
    }
}

#[test]
fn a_trapping_store_of_a_uniform_value_is_a_uniform_exit() {
    // Every thread of the workgroup traps together, as with a uniform fault.
    let t = metal();
    let body = vec![trapping_store(lit(300)), Stmt::Barrier];
    ok(&program(&t, trapping_params(), body), &t);
}

#[test]
fn a_trapping_store_after_the_last_collective_is_accepted() {
    let t = metal();
    let body = vec![Stmt::Barrier, trapping_store(thread_x())];
    ok(&program(&t, trapping_params(), body), &t);
}

#[test]
fn a_cooperative_fold_element_is_evaluated_under_varying_control() {
    // The element runs only for the lanes inside the count, so a subgroup
    // operation in it would be reached by a partial warp.
    let t = metal();
    let shuffled = Expr::SubgroupShuffle {
        value: Box::new(load_f32("in", thread_x())),
        src_lane: Box::new(lit(0)),
    };
    let f = |scope, elem| {
        fold(
            FoldOp::Max,
            ScalarType::F32,
            scope,
            FoldOrder::defined(32),
            (3, 4),
            Size::lit(64),
            elem,
        )
    };
    for scope in [FoldScope::Subgroup, FoldScope::Workgroup, FoldScope::Grid] {
        let errors = errors_of(
            &program(&t, io_params(), vec![f(scope, shuffled.clone())]),
            &t,
        );
        assert!(
            errors
                .iter()
                .any(|e| matches!(e, ValidationError::SubgroupNotUniform { .. })),
            "{scope:?}: {errors:?}"
        );
    }
    // A serial fold runs the element on every trip of its own loop.
    ok(
        &program(&t, io_params(), vec![f(FoldScope::Serial, shuffled)]),
        &t,
    );
}

#[test]
fn serial_fold_element_inherits_enclosing_subgroup_control() {
    let t = metal();
    let shuffled = Expr::SubgroupShuffle {
        value: Box::new(load_f32("in", thread_x())),
        src_lane: Box::new(lit(0)),
    };
    let serial = || {
        fold(
            FoldOp::Max,
            ScalarType::F32,
            FoldScope::Serial,
            FoldOrder::defined(32),
            (3, 4),
            Size::lit(64),
            shuffled.clone(),
        )
    };
    let uniform = Stmt::If {
        cond: eq(group_x(), lit(0)),
        then_block: vec![serial()],
        else_block: vec![],
    };
    ok(&program(&t, io_params(), vec![uniform]), &t);
    let errors = errors_of(
        &program(&t, io_params(), vec![varying_branch(vec![serial()])]),
        &t,
    );
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ValidationError::SubgroupNotUniform {
                hazard: ControlHazard::NonUniformControl(Uniformity::Varying),
                ..
            }
        )),
        "{errors:?}"
    );
}

#[test]
fn serial_fold_element_subgroup_observes_prior_exits() {
    let t = metal();
    let serial = || {
        fold(
            FoldOp::Max,
            ScalarType::F32,
            FoldScope::Serial,
            FoldOrder::defined(32),
            (3, 4),
            Size::lit(64),
            Expr::SubgroupShuffle {
                value: Box::new(load_f32("in", var(4))),
                src_lane: Box::new(lit(0)),
            },
        )
    };
    let uniform_exit = Stmt::If {
        cond: eq(group_x(), lit(0)),
        then_block: vec![Stmt::Return],
        else_block: vec![],
    };
    ok(&program(&t, io_params(), vec![uniform_exit, serial()]), &t);
    for exit in [
        Stmt::Return,
        Stmt::Fault(FaultRecord {
            code: 7,
            detail: None,
        }),
    ] {
        let errors = errors_of(
            &program(&t, io_params(), vec![varying_branch(vec![exit]), serial()]),
            &t,
        );
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::SubgroupNotUniform {
                    hazard: ControlHazard::AfterDivergentExit,
                    ..
                }
            )),
            "{errors:?}"
        );
    }
}

#[test]
fn fold_and_scan_element_index_scope_compatibility() {
    use radix_kir::fold::{Domain, SlotOrder};
    use radix_kir::scan::{Scan, ScanOp, ScanOrder, ScanTotal};

    let t = metal();
    let params = vec![Param::buffer("out", ScalarType::U64, Access::Write)];
    for count in [0, 64] {
        let fold_stmt = fold(
            FoldOp::Sum,
            ScalarType::U64,
            FoldScope::Serial,
            FoldOrder::defined(32),
            (3, 4),
            Size::lit(count),
            add(var(4), var(1)),
        );
        let scan_stmt = Stmt::Scan(Scan {
            op: ScanOp::Sum,
            total: ScanTotal::Inclusive,
            domain: Domain {
                count: Size::lit(count),
                index: v(4),
                elem: Box::new(add(var(4), var(1))),
            },
            order: ScanOrder::Blocked {
                block: Size::lit(64),
                carry_order: SlotOrder::Ascending,
            },
            output: buf("out", var(4)),
        });
        for stmt in [fold_stmt, scan_stmt] {
            let outer = Stmt::Let {
                var: v(1),
                value: lit(7),
            };
            ok(
                &program(&t, params.clone(), vec![outer.clone(), stmt.clone()]),
                &t,
            );
            let leaked_index = Stmt::Let {
                var: v(5),
                value: var(4),
            };
            let errors = errors_of(
                &program(&t, params.clone(), vec![outer, stmt, leaked_index]),
                &t,
            );
            assert!(
                errors.iter().any(
                    |e| matches!(e, ValidationError::UndefinedVariable { var, .. } if *var == v(4))
                ),
                "{errors:?}"
            );
        }
    }
}

#[test]
fn fold_and_scan_element_legalization_refuses_checked_preludes() {
    use radix_kir::fold::{Domain, SlotOrder};
    use radix_kir::scan::{Scan, ScanOp, ScanOrder, ScanTotal};
    use radix_kir::{LegalizeError, legalize};

    let t = metal();
    let params = vec![
        Param::buffer("in", ScalarType::U64, Access::Read),
        Param::buffer("out", ScalarType::U64, Access::Write),
    ];
    let load = || radix_kir::build::expr::load(buf("in", var(4)));
    for count in [0, 64] {
        // The prelude must also be refused when it originates in a nested
        // operand, rather than at the element expression's root.
        for checked in [
            add(load(), load()),
            radix_kir::build::expr::bit_not(add(load(), load())),
            radix_kir::build::expr::select(eq(var(4), lit(0)), add(load(), load()), load()),
            radix_kir::build::expr::select(eq(var(4), lit(0)), load(), add(load(), load())),
            radix_kir::build::expr::select(eq(add(load(), load()), load()), load(), load()),
        ] {
            let fold_stmt = fold(
                FoldOp::Sum,
                ScalarType::U64,
                FoldScope::Serial,
                FoldOrder::defined(32),
                (3, 4),
                Size::lit(count),
                checked.clone(),
            );
            let p = program(&t, params.clone(), vec![fold_stmt]);
            assert_eq!(
                legalize(&p, &t).unwrap_err(),
                LegalizeError::UnsupportedNumeric {
                    operation: "checked arithmetic in a fold element".into(),
                }
            );
            let scan = Stmt::Scan(Scan {
                op: ScanOp::Sum,
                total: ScanTotal::Inclusive,
                domain: Domain {
                    count: Size::lit(count),
                    index: v(4),
                    elem: Box::new(checked),
                },
                order: ScanOrder::Blocked {
                    block: Size::lit(64),
                    carry_order: SlotOrder::Ascending,
                },
                output: buf("out", var(4)),
            });
            let p = program(&t, params.clone(), vec![scan]);
            assert_eq!(
                legalize(&p, &t).unwrap_err(),
                LegalizeError::UnsupportedNumeric {
                    operation: "checked arithmetic in a scan element".into(),
                }
            );
        }
    }
    for count in [0, 64] {
        let plain = fold(
            FoldOp::Sum,
            ScalarType::U64,
            FoldScope::Serial,
            FoldOrder::defined(32),
            (3, 4),
            Size::lit(count),
            load(),
        );
        legalize(&program(&t, params.clone(), vec![plain]), &t).unwrap();
        let plain_scan = Stmt::Scan(Scan {
            op: ScanOp::Sum,
            total: ScanTotal::Inclusive,
            domain: Domain {
                count: Size::lit(count),
                index: v(4),
                elem: Box::new(load()),
            },
            order: ScanOrder::Blocked {
                block: Size::lit(64),
                carry_order: SlotOrder::Ascending,
            },
            output: buf("out", var(4)),
        });
        legalize(&program(&t, params.clone(), vec![plain_scan]), &t).unwrap();
    }
}

// ---- subgroup uniformity ------------------------------------------------------

fn broadcast_stmt() -> Stmt {
    Stmt::Let {
        var: v(1),
        value: Expr::SubgroupBroadcast {
            value: Box::new(thread_x()),
            lane: Box::new(lit(0)),
        },
    }
}

#[test]
fn subgroup_operations_need_subgroup_uniform_control() {
    let t = metal();
    ok(&program(&t, io_params(), vec![broadcast_stmt()]), &t);
    // Subgroup-uniform control (a value broadcast within the subgroup) is enough.
    let uniform_in_subgroup = Stmt::If {
        cond: eq(
            Expr::SubgroupBroadcast {
                value: Box::new(thread_x()),
                lane: Box::new(lit(0)),
            },
            lit(0),
        ),
        then_block: vec![broadcast_stmt()],
        else_block: vec![],
    };
    ok(&program(&t, io_params(), vec![uniform_in_subgroup]), &t);
    let errors = errors_of(
        &program(
            &t,
            io_params(),
            vec![varying_branch(vec![broadcast_stmt()])],
        ),
        &t,
    );
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::SubgroupNotUniform { .. })),
        "{errors:?}"
    );
}

#[test]
fn subgroup_fold_under_a_varying_branch_is_refused() {
    let t = metal();
    let f = fold(
        FoldOp::Sum,
        ScalarType::F32,
        FoldScope::Subgroup,
        FoldOrder::defined(32),
        (3, 4),
        Size::lit(32),
        load_f32("in", var(4)),
    );
    let errors = errors_of(&program(&t, io_params(), vec![varying_branch(vec![f])]), &t);
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::SubgroupNotUniform { .. }))
    );
}

// ---- workgroup uniformity -----------------------------------------------------

fn workgroup_broadcast_stmt() -> Stmt {
    Stmt::Let {
        var: v(1),
        value: Expr::WorkgroupBroadcast {
            value: Box::new(thread_x()),
        },
    }
}

#[test]
fn workgroup_broadcast_needs_uniform_control() {
    let t = metal();
    ok(
        &program(&t, io_params(), vec![workgroup_broadcast_stmt()]),
        &t,
    );
    let errors = errors_of(
        &program(
            &t,
            io_params(),
            vec![varying_branch(vec![workgroup_broadcast_stmt()])],
        ),
        &t,
    );
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ValidationError::BarrierNotUniform { operation, .. }
                if operation == "workgroup broadcast"
        )),
        "{errors:?}"
    );
}

#[test]
fn workgroup_broadcast_rejects_a_collective_operand() {
    let t = metal();
    let nested = Stmt::Let {
        var: v(1),
        value: Expr::WorkgroupBroadcast {
            value: Box::new(Expr::WorkgroupBroadcast {
                value: Box::new(thread_x()),
            }),
        },
    };
    let errors = errors_of(&program(&t, io_params(), vec![nested]), &t);
    assert!(errors.iter().any(|e| matches!(e,
        ValidationError::BarrierNotUniform { operation, .. } if operation == "workgroup broadcast")), "{errors:?}");
}

#[test]
fn a_workgroup_fold_under_a_broadcast_branch_is_accepted() {
    let t = metal();
    let f = fold(
        FoldOp::Sum,
        ScalarType::F32,
        FoldScope::Workgroup,
        FoldOrder::defined(64),
        (3, 4),
        Size::lit(64),
        load_f32("in", var(4)),
    );
    let guarded = Stmt::If {
        cond: eq(
            Expr::WorkgroupBroadcast {
                value: Box::new(thread_x()),
            },
            lit(0),
        ),
        then_block: vec![f],
        else_block: vec![],
    };
    ok(&program(&t, io_params(), vec![guarded]), &t);
}

// ---- launches -----------------------------------------------------------------

fn launch(workgroup: [u64; 3], grid: [u64; 3]) -> Launch {
    Launch {
        workgroup: workgroup.map(Size::lit),
        grid: grid.map(Size::lit),
    }
}

#[test]
fn literal_workgroups_must_fit_the_target() {
    let t = metal();
    ok(
        &program_with_launch(&t, io_params(), vec![], launch([32, 32, 1], [1, 1, 1])),
        &t,
    );
    let errors = errors_of(
        &program_with_launch(&t, io_params(), vec![], launch([64, 32, 1], [1, 1, 1])),
        &t,
    );
    assert!(matches!(
        errors[0],
        ValidationError::LaunchExceedsWorkgroup {
            requested: 2048,
            max: 1024,
            ..
        }
    ));
    let wgsl = Target::wgsl();
    let errors = errors_of(
        &program_with_launch(&wgsl, io_params(), vec![], launch([512, 1, 1], [1, 1, 1])),
        &wgsl,
    );
    assert!(matches!(
        errors[0],
        ValidationError::LaunchExceedsWorkgroup { max: 256, .. }
    ));
}

#[test]
fn literal_grids_must_fit_and_zero_workgroups_are_refused() {
    let wgsl = Target::wgsl();
    ok(
        &program_with_launch(
            &wgsl,
            io_params(),
            vec![],
            launch([64, 1, 1], [65_535, 1, 1]),
        ),
        &wgsl,
    );
    let errors = errors_of(
        &program_with_launch(
            &wgsl,
            io_params(),
            vec![],
            launch([64, 1, 1], [65_536, 1, 1]),
        ),
        &wgsl,
    );
    assert!(matches!(
        errors[0],
        ValidationError::LaunchExceedsGrid {
            axis: 0,
            requested: 65_536,
            ..
        }
    ));
    for grid in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
        ok(
            &program_with_launch(&wgsl, io_params(), vec![], launch([64, 1, 1], grid)),
            &wgsl,
        );
    }
    let errors = errors_of(
        &program_with_launch(&wgsl, io_params(), vec![], launch([0, 1, 1], [1, 1, 1])),
        &wgsl,
    );
    assert!(matches!(
        errors[0],
        ValidationError::LaunchZero {
            what: "workgroup",
            ..
        }
    ));
}

#[test]
fn launches_without_literal_sizes_are_deferred_not_passed_silently() {
    let t = metal();
    let program = program_with_launch(
        &t,
        vec![
            Param::buffer("in", ScalarType::F32, Access::Read),
            Param::extent("in", 0),
        ],
        vec![],
        Launch::linear(Size::extent("in", 0), Size::lit(1)),
    );
    let mut program = program;
    program.extent_map = radix_kir::ExtentMap::default().identity("in", 0);
    let report = validate(&program, &t).unwrap();
    assert_eq!(report.deferred_to_launch.len(), 1);
    assert!(report.deferred_to_launch[0].contains("workgroup"));
}

// ---- arrays -------------------------------------------------------------------

fn with_shared(target: &Target, arrays: Vec<SharedArray>) -> radix_kir::Program {
    let mut program = program(target, io_params(), vec![]);
    kernel_mut(&mut program.stages[0]).shared = arrays;
    program
}

fn shared(name: &str, len: Size, max_len: Option<u64>) -> SharedArray {
    SharedArray {
        name: name.into(),
        elem: ScalarType::F32.into(),
        len,
        stride: None,
        max_len,
    }
}

#[test]
fn shared_arrays_with_literal_length_must_fit() {
    let t = metal();
    ok(
        &with_shared(&t, vec![shared("tile", Size::lit(8192), None)]),
        &t,
    ); // exactly 32 KiB
    let errors = errors_of(
        &with_shared(&t, vec![shared("tile", Size::lit(8193), None)]),
        &t,
    );
    assert!(matches!(
        errors[0],
        ValidationError::ArraysTooLarge {
            space: "shared",
            bytes: 32_772,
            max: 32_768,
            ..
        }
    ));
    // Arrays add up.
    let errors = errors_of(
        &with_shared(
            &t,
            vec![
                shared("a", Size::lit(6000), None),
                shared("b", Size::lit(6000), None),
            ],
        ),
        &t,
    );
    assert!(matches!(errors[0], ValidationError::ArraysTooLarge { .. }));
    // 40 KiB fits NVPTX's 48 KiB but not Metal's 32 KiB.
    let nv = Target::nvptx_sm80();
    ok(
        &with_shared(&nv, vec![shared("tile", Size::lit(10_240), None)]),
        &nv,
    );
}

#[test]
fn shared_arrays_with_unknown_length_need_a_declared_bound() {
    let t = metal();
    let mut program = with_shared(&t, vec![shared("tile", Size::extent("in", 1), None)]);
    kernel_mut(&mut program.stages[0])
        .params
        .push(Param::extent("in", 1));
    kernel_mut(&mut program.stages[0])
        .signature
        .push(Param::extent("in", 1));
    program.extent_map = radix_kir::ExtentMap::default().identity("in", 1);
    let errors = errors_of(&program, &t);
    assert!(matches!(errors[0], ValidationError::ArrayUnbounded { .. }));
    kernel_mut(&mut program.stages[0]).shared[0].max_len = Some(4096);
    ok(&program, &t);
    kernel_mut(&mut program.stages[0]).shared[0].max_len = Some(100_000);
    assert!(matches!(
        errors_of(&program, &t)[0],
        ValidationError::ArraysTooLarge { .. }
    ));
}

#[test]
fn private_arrays_are_checked_where_the_target_has_a_limit() {
    let nv = Target::nvptx_sm80();
    let array = |len| PrivateArray {
        name: "part".into(),
        elem: ScalarType::F32.into(),
        len: Size::lit(len),
        max_len: None,
        init: None,
    };
    let mut program = program(&nv, io_params(), vec![]);
    kernel_mut(&mut program.stages[0]).private = vec![array(128)]; // the row-statistics partials
    ok(&program, &nv);
    kernel_mut(&mut program.stages[0]).private = vec![array(200_000)]; // 800 KB > 512 KiB of local memory
    assert!(matches!(
        errors_of(&program, &nv)[0],
        ValidationError::ArraysTooLarge {
            space: "private",
            ..
        }
    ));
    // A private array with a run-time length and no bound is refused everywhere.
    let t = metal();
    let mut program = common::program(&t, io_params(), vec![]);
    kernel_mut(&mut program.stages[0])
        .params
        .push(Param::extent("in", 1));
    kernel_mut(&mut program.stages[0])
        .signature
        .push(Param::extent("in", 1));
    program.extent_map = radix_kir::ExtentMap::default().identity("in", 1);
    kernel_mut(&mut program.stages[0]).private = vec![PrivateArray {
        name: "p".into(),
        elem: ScalarType::F32.into(),
        len: Size::extent("in", 1),
        max_len: None,
        init: None,
    }];
    assert!(matches!(
        errors_of(&program, &t)[0],
        ValidationError::ArrayUnbounded { .. }
    ));
}

// ---- fragments ----------------------------------------------------------------

fn tile_program(target: &Target, tier: KernelTier, shape: FragShape) -> radix_kir::Program {
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape,
    };
    let body = vec![
        Stmt::FragLoad {
            frag: FragId(0),
            spec,
            from: buf("in", lit(0)),
            pitch: lit(8),
            transpose: false,
        },
        Stmt::FragLoad {
            frag: FragId(1),
            spec,
            from: buf("in", lit(64)),
            pitch: lit(8),
            transpose: true,
        },
        Stmt::FragLoad {
            frag: FragId(2),
            spec,
            from: buf("out", lit(0)),
            pitch: lit(8),
            transpose: false,
        },
        Stmt::TileMma {
            spec,
            a: FragId(0),
            b: FragId(1),
            acc: FragId(2),
        },
        Stmt::FragStore {
            frag: FragId(2),
            to: buf("out", lit(0)),
            pitch: lit(8),
            epilogue: None,
        },
    ];
    let mut program = program(
        target,
        vec![
            Param::buffer("in", ScalarType::F32, Access::Read),
            Param::buffer("out", ScalarType::F32, Access::ReadWrite),
        ],
        body,
    );
    program.tier = tier;
    program
}

#[test]
fn fragments_must_exist_for_target_element_and_tier() {
    let m = FragShape { m: 8, n: 8, k: 8 };
    let metal = metal();
    ok(&tile_program(&metal, KernelTier::Default, m), &metal);
    ok(&tile_program(&metal, KernelTier::Relaxed, m), &metal);
    // NVIDIA has tf32 tensor cores only: nothing at the default tier.
    let nv = Target::nvptx_sm80();
    let tf32 = FragShape { m: 16, n: 8, k: 8 };
    let errors = errors_of(&tile_program(&nv, KernelTier::Default, tf32), &nv);
    assert!(errors.iter().any(|e| matches!(
        e,
        ValidationError::FragmentUnavailable {
            tier: KernelTier::Default,
            ..
        }
    )));
    ok(&tile_program(&nv, KernelTier::Relaxed, tf32), &nv);
    // A shape the table does not list is refused too.
    assert!(validate(&tile_program(&nv, KernelTier::Relaxed, m), &nv).is_err());
    // AMD: f32-exact at default, xf32 shape only from relaxed.
    let amd = Target::amdgcn_gfx942();
    ok(
        &tile_program(&amd, KernelTier::Default, FragShape { m: 16, n: 16, k: 4 }),
        &amd,
    );
    errors_of(
        &tile_program(&amd, KernelTier::Default, FragShape { m: 16, n: 16, k: 8 }),
        &amd,
    );
    ok(
        &tile_program(&amd, KernelTier::Relaxed, FragShape { m: 16, n: 16, k: 8 }),
        &amd,
    );
    for target in [Target::wgsl(), Target::cranelift()] {
        errors_of(&tile_program(&target, KernelTier::Unsafe, m), &target);
    }
}

#[test]
fn a_fragment_must_be_loaded_before_use() {
    let t = metal();
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 8, n: 8, k: 8 },
    };
    let body = vec![Stmt::TileMma {
        spec,
        a: FragId(0),
        b: FragId(1),
        acc: FragId(2),
    }];
    let errors = errors_of(&program(&t, io_params(), body), &t);
    assert_eq!(
        errors
            .iter()
            .filter(|e| matches!(e, ValidationError::UndefinedFragment { .. }))
            .count(),
        3
    );
}

#[test]
fn a_filled_fragment_is_defined_and_a_fill_needs_a_fragment_for_the_target() {
    let spec = FragmentSpec {
        elem: ScalarType::F32,
        shape: FragShape { m: 8, n: 8, k: 8 },
    };
    let body = vec![
        Stmt::FragFill {
            frag: FragId(2),
            spec,
            value: Expr::f32(0.0),
        },
        Stmt::FragLoad {
            frag: FragId(0),
            spec,
            from: buf("in", lit(0)),
            pitch: lit(8),
            transpose: false,
        },
        Stmt::FragLoad {
            frag: FragId(1),
            spec,
            from: buf("in", lit(64)),
            pitch: lit(8),
            transpose: true,
        },
        Stmt::TileMma {
            spec,
            a: FragId(0),
            b: FragId(1),
            acc: FragId(2),
        },
        Stmt::FragStore {
            frag: FragId(2),
            to: buf("out", lit(0)),
            pitch: lit(8),
            epilogue: None,
        },
    ];
    let t = metal();
    ok(&program(&t, io_params(), body.clone()), &t);
    // The fill alone asks for a fragment shape: NVIDIA has none at the default tier.
    let nv = Target::nvptx_sm80();
    let errors = errors_of(&program(&nv, io_params(), body), &nv);
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::FragmentUnavailable { .. })),
        "{errors:?}"
    );
    // A fill's value expression is checked like any other.
    let fill = vec![Stmt::FragFill {
        frag: FragId(0),
        spec,
        value: var(9),
    }];
    assert!(matches!(
        errors_of(&program(&t, io_params(), fill), &t)[0],
        ValidationError::UndefinedVariable { .. }
    ));
}

// ---- sizes --------------------------------------------------------------------

#[test]
fn malformed_sizes_are_refused() {
    let t = metal();
    let errors = errors_of(
        &with_shared(
            &t,
            vec![shared("a", Size::lit(4).div_ceil(Size::lit(0)), Some(4))],
        ),
        &t,
    );
    assert!(errors.iter().any(|e| matches!(
        e,
        ValidationError::Size {
            error: SizeError::DivideByZero(_),
            ..
        }
    )));
    let mut program = program(&t, io_params(), vec![]);
    program.scratch.push(radix_kir::Scratch {
        name: "s".into(),
        elem: ScalarType::F32.into(),
        len: Size::lit(u64::MAX).plus(Size::lit(1)),
        init: radix_kir::ScratchInit::Zero,
    });
    let errors = errors_of(&program, &t);
    assert!(errors.iter().any(|e| matches!(
        e,
        ValidationError::Size {
            error: SizeError::Overflow(_),
            ..
        }
    )));
    // A size naming an undeclared buffer is a refusal, too.
    let mut program = common::program(&t, io_params(), vec![]);
    program.stages[0].launch = Launch::linear(Size::lit(32), Size::extent("nope", 0));
    assert!(
        errors_of(&program, &t)
            .iter()
            .any(|e| matches!(e, ValidationError::UnknownName { .. }))
    );
}

// ---- scoping ------------------------------------------------------------------

#[test]
fn variables_are_defined_before_use_and_not_redefined() {
    let t = metal();
    let errors = errors_of(
        &program(
            &t,
            io_params(),
            vec![Stmt::Let {
                var: v(1),
                value: var(0),
            }],
        ),
        &t,
    );
    assert!(matches!(
        errors[0],
        ValidationError::UndefinedVariable { .. }
    ));
    let body = vec![
        Stmt::Let {
            var: v(0),
            value: lit(1),
        },
        Stmt::Let {
            var: v(0),
            value: lit(2),
        },
    ];
    assert!(matches!(
        errors_of(&program(&t, io_params(), body), &t)[0],
        ValidationError::RedefinedVariable { .. }
    ));
    // A binding made inside a branch is not visible after it.
    let body = vec![
        Stmt::If {
            cond: eq(group_x(), lit(0)),
            then_block: vec![Stmt::Let {
                var: v(0),
                value: lit(1),
            }],
            else_block: vec![],
        },
        Stmt::Let {
            var: v(1),
            value: var(0),
        },
    ];
    assert!(matches!(
        errors_of(&program(&t, io_params(), body), &t)[0],
        ValidationError::UndefinedVariable { .. }
    ));
}

#[test]
fn assign_writes_only_mutable_locals() {
    let t = metal();
    let body = vec![
        Stmt::Let {
            var: v(0),
            value: lit(1),
        },
        Stmt::Assign {
            var: v(0),
            value: lit(2),
        },
    ];
    assert!(matches!(
        errors_of(&program(&t, io_params(), body), &t)[0],
        ValidationError::AssignToImmutable { .. }
    ));
    let body = vec![
        Stmt::Var {
            var: v(0),
            ty: ScalarType::U32.into(),
        },
        Stmt::Assign {
            var: v(0),
            value: lit(2),
        },
        Stmt::Let {
            var: v(1),
            value: var(0),
        },
    ];
    ok(&program(&t, io_params(), body), &t);
}

#[test]
fn break_is_legal_only_directly_inside_a_loop() {
    let t = metal();
    assert!(matches!(
        errors_of(&program(&t, io_params(), vec![Stmt::Break]), &t)[0],
        ValidationError::BreakOutsideLoop { .. }
    ));
    let in_for = Stmt::For {
        var: v(0),
        from: lit(0),
        to: lit(4),
        step: Size::lit(1),
        law: None,
        body: vec![Stmt::Break],
    };
    assert!(matches!(
        errors_of(&program(&t, io_params(), vec![in_for]), &t)[0],
        ValidationError::BreakInCountedLoop { .. }
    ));
    ok(
        &program(
            &t,
            io_params(),
            vec![Stmt::Loop {
                body: vec![Stmt::Break],
            }],
        ),
        &t,
    );
}

#[test]
fn references_name_declared_things() {
    let t = metal();
    let errors = errors_of(
        &program(
            &t,
            io_params(),
            vec![store_f32("missing", lit(0), Expr::f32(0.0))],
        ),
        &t,
    );
    assert!(matches!(
        &errors[0],
        ValidationError::UnknownName { kind: "buffer", .. }
    ));
    let errors = errors_of(
        &program(
            &t,
            io_params(),
            vec![Stmt::Let {
                var: v(0),
                value: Expr::ExtentOf {
                    buffer: "in".into(),
                    axis: 0,
                },
            }],
        ),
        &t,
    );
    assert!(matches!(
        &errors[0],
        ValidationError::UnknownName {
            kind: "extent parameter",
            ..
        }
    ));
    let errors = errors_of(
        &program(
            &t,
            io_params(),
            vec![Stmt::Let {
                var: v(0),
                value: load_f32("in", Expr::ScalarOf("n".into())),
            }],
        ),
        &t,
    );
    assert!(matches!(
        &errors[0],
        ValidationError::UnknownName {
            kind: "scalar parameter",
            ..
        }
    ));
}

#[test]
fn every_extent_parameter_needs_an_extent_map_entry() {
    let t = metal();
    let mut program = program(
        &t,
        vec![
            Param::buffer("in", ScalarType::F32, Access::Read),
            Param::extent("in", 1),
        ],
        vec![],
    );
    // The builder adds identity entries for a stage's extents; drop them to make the program invalid.
    program.extent_map = radix_kir::ExtentMap::default();
    assert!(matches!(
        errors_of(&program, &t)[0],
        ValidationError::MissingExtentMapping { axis: 1, .. }
    ));
    // A resident-transpose entry maps the logical axis to a different physical one.
    program.extent_map = radix_kir::ExtentMap::default().remapped(("in", 1), ("in", 0));
    ok(&program, &t);
}

#[test]
fn atomics_carry_the_operands_their_operation_needs() {
    let t = metal();
    let atomic = |op, expected| Stmt::Atomic {
        op,
        target: buf("out", lit(0)),
        value: lit(1),
        expected,
        scope: Scope::Device,
        order: MemoryOrder::Relaxed,
        result: None,
    };
    assert!(matches!(
        errors_of(
            &program(
                &t,
                vec![Param::buffer("out", ScalarType::U32, Access::ReadWrite)],
                vec![atomic(AtomicOp::CompareExchange, None)]
            ),
            &t
        )[0],
        ValidationError::BadAtomic { .. }
    ));
    assert!(matches!(
        errors_of(
            &program(
                &t,
                vec![Param::buffer("out", ScalarType::U32, Access::ReadWrite)],
                vec![atomic(AtomicOp::Add, Some(lit(0)))]
            ),
            &t
        )[0],
        ValidationError::BadAtomic { .. }
    ));
    ok(
        &program(
            &t,
            vec![Param::buffer("out", ScalarType::U32, Access::ReadWrite)],
            vec![
                atomic(AtomicOp::CompareExchange, Some(lit(0))),
                atomic(AtomicOp::Add, None),
            ],
        ),
        &t,
    );
}

// ---- fold order policy --------------------------------------------------------

#[test]
fn defined_folds_need_a_power_of_two_partial_count() {
    let t = metal();
    let f = |partials| {
        fold(
            FoldOp::Sum,
            ScalarType::F32,
            FoldScope::Serial,
            FoldOrder::defined(partials),
            (3, 4),
            Size::lit(8),
            load_f32("in", var(4)),
        )
    };
    ok(&program(&t, io_params(), vec![f(128)]), &t);
    assert!(matches!(
        errors_of(&program(&t, io_params(), vec![f(96)]), &t)[0],
        ValidationError::InvalidFoldOrder { .. }
    ));
    assert!(matches!(
        errors_of(&program(&t, io_params(), vec![f(0)]), &t)[0],
        ValidationError::InvalidFoldOrder { .. }
    ));
}

#[test]
fn hardware_ordered_float_sums_are_allowed_in_a_bounded_program_at_every_tier() {
    let t = metal();
    let f = |op, ty| {
        fold(
            op,
            ty,
            FoldScope::Subgroup,
            FoldOrder::Target,
            (3, 4),
            Size::lit(32),
            if ty == ScalarType::U32 {
                lit(1)
            } else {
                load_f32("in", var(4))
            },
        )
    };
    let mut sum = program(&t, io_params(), vec![f(FoldOp::Sum, ScalarType::F32)]);
    assert_eq!(sum.determinism, Determinism::Bounded);
    ok(&sum, &t);
    for tier in [KernelTier::Relaxed, KernelTier::Unsafe] {
        sum.tier = tier;
        ok(&sum, &t);
    }
    ok(
        &program(&t, io_params(), vec![f(FoldOp::Max, ScalarType::F32)]),
        &t,
    );
    ok(
        &program(&t, io_params(), vec![f(FoldOp::Sum, ScalarType::U32)]),
        &t,
    );
}

#[test]
fn a_deterministic_program_refuses_hardware_ordered_float_folds_by_name() {
    let t = metal();
    let f = |op, ty| {
        fold(
            op,
            ty,
            FoldScope::Subgroup,
            FoldOrder::Target,
            (3, 4),
            Size::lit(32),
            if ty == ScalarType::U32 {
                lit(1)
            } else {
                load_f32("in", var(4))
            },
        )
    };
    for op in [FoldOp::Sum, FoldOp::Product, FoldOp::Mean] {
        let mut p = program(&t, io_params(), vec![f(op, ScalarType::F32)]);
        p.determinism = Determinism::Deterministic;
        let errors = errors_of(&p, &t);
        assert!(
            matches!(errors[0], ValidationError::NondeterministicFold { op: name, ty: ScalarType::F32, .. } if name == op.name()),
            "{errors:?}"
        );
        assert!(
            errors[0].to_string().contains("deterministic program"),
            "{}",
            errors[0]
        );
        // The relaxed tier does not lift it: determinism is orthogonal to the tier.
        p.tier = KernelTier::Relaxed;
        assert!(matches!(
            errors_of(&p, &t)[0],
            ValidationError::NondeterministicFold { .. }
        ));
    }
    // Order-independent operations, integer folds and defined float folds stay legal.
    let det = |stmt| {
        let mut p = program(&t, io_params(), vec![stmt]);
        p.determinism = Determinism::Deterministic;
        p
    };
    ok(&det(f(FoldOp::Max, ScalarType::F32)), &t);
    ok(&det(f(FoldOp::Sum, ScalarType::U32)), &t);
    ok(
        &det(fold(
            FoldOp::Sum,
            ScalarType::F32,
            FoldScope::Subgroup,
            FoldOrder::defined(32),
            (3, 4),
            Size::lit(32),
            load_f32("in", var(4)),
        )),
        &t,
    );
}

#[test]
fn a_deterministic_program_refuses_atomic_float_accumulation_by_name() {
    let t = metal();
    let atomic = |op, buffer: &str| Stmt::Atomic {
        op,
        target: buf(buffer, lit(0)),
        value: if buffer == "count" {
            lit(1)
        } else {
            Expr::f32(1.0)
        },
        expected: None,
        scope: Scope::Device,
        order: MemoryOrder::Relaxed,
        result: None,
    };
    let params = vec![
        Param::buffer("in", ScalarType::F32, Access::Read),
        Param::buffer("out", ScalarType::F32, Access::ReadWrite),
        Param::buffer("count", ScalarType::U32, Access::ReadWrite),
    ];
    let mut p = program(&t, params.clone(), vec![atomic(AtomicOp::Add, "out")]);
    p.tier = KernelTier::Relaxed;
    ok(&p, &t);
    p.determinism = Determinism::Deterministic;
    let errors = errors_of(&p, &t);
    assert!(
        matches!(&errors[0], ValidationError::NondeterministicAtomic { place, .. } if place == "out"),
        "{errors:?}"
    );
    // Integer accumulation and float exchange are exact, so they stay legal.
    let mut ints = program(
        &t,
        params.clone(),
        vec![
            atomic(AtomicOp::Add, "count"),
            atomic(AtomicOp::Exchange, "out"),
        ],
    );
    ints.determinism = Determinism::Deterministic;
    ok(&ints, &t);
}

#[test]
fn the_builder_sets_determinism_and_the_dump_shows_it() {
    let t = metal();
    let mut builder = ProgramBuilder::new("d", &t, KernelTier::Default);
    builder.determinism(Determinism::Deterministic);
    let p = builder.build();
    assert_eq!(p.determinism, Determinism::Deterministic);
    assert!(
        radix_kir::dump::dump(&p)
            .starts_with("program d target=metal tier=default determinism=deterministic\n")
    );
    assert_eq!(
        ProgramBuilder::new("b", &t, KernelTier::Default)
            .build()
            .determinism,
        Determinism::Bounded
    );
}

// ---- stores keep their policy -------------------------------------------------

fn dot_program(param: ScalarType) -> radix_kir::Program {
    let t = metal();
    let wide = |at| {
        Expr::load(
            buf("w", lit(at)),
            AccessWidth::W4,
            radix_kir::AlignFact::Bytes(16),
        )
    };
    let body = vec![Stmt::Let {
        var: v(0),
        value: Expr::Dot {
            a: Box::new(wide(0)),
            b: Box::new(wide(4)),
            width: AccessWidth::W4,
            order: radix_kir::ir::DotOrder::Target,
        },
    }];
    program(&t, vec![Param::buffer("w", param, Access::Read)], body)
}

#[test]
fn a_deterministic_program_refuses_a_target_ordered_float_dot_but_not_an_integer_one() {
    let t = metal();
    let mut float = dot_program(ScalarType::F32);
    ok(&float, &t);
    float.determinism = Determinism::Deterministic;
    let errors = errors_of(&float, &t);
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ValidationError::NondeterministicOperation {
                op: "dot",
                ty: ScalarType::F32,
                ..
            }
        )),
        "{errors:?}"
    );
    // The relaxed tier does not lift it.
    float.tier = KernelTier::Relaxed;
    assert!(
        errors_of(&float, &t)
            .iter()
            .any(|e| matches!(e, ValidationError::NondeterministicOperation { .. }))
    );
    // An integer dot is exact in any order.
    let mut ints = dot_program(ScalarType::I32);
    ints.determinism = Determinism::Deterministic;
    ok(&ints, &t);
}

#[test]
fn a_deterministic_program_refuses_a_float_tile_multiply_but_not_an_integer_one() {
    let t = metal();
    let mut float = tile_program(&t, KernelTier::Default, FragShape { m: 8, n: 8, k: 8 });
    ok(&float, &t);
    float.determinism = Determinism::Deterministic;
    let errors = errors_of(&float, &t);
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ValidationError::NondeterministicOperation {
                op: "tile-mma",
                ty: ScalarType::F32,
                ..
            }
        )),
        "{errors:?}"
    );
    // An integer tile accumulates in i32, which is exact in any order.
    let nv = Target::nvptx_sm80();
    let spec = FragmentSpec {
        elem: ScalarType::I8,
        shape: FragShape { m: 16, n: 8, k: 32 },
    };
    let load = |frag, name: &str| Stmt::FragLoad {
        frag: FragId(frag),
        spec,
        from: buf(name, lit(0)),
        pitch: lit(32),
        transpose: false,
    };
    let body = vec![
        load(0, "a"),
        load(1, "b"),
        Stmt::FragFill {
            frag: FragId(2),
            spec,
            value: lit(0),
        },
        Stmt::TileMma {
            spec,
            a: FragId(0),
            b: FragId(1),
            acc: FragId(2),
        },
    ];
    let params = vec![
        Param::buffer("a", ScalarType::I8, Access::Read),
        Param::buffer("b", ScalarType::I8, Access::Read),
    ];
    let mut ints = program(&nv, params, body);
    ints.determinism = Determinism::Deterministic;
    let errors = validate(&ints, &nv).err().unwrap_or_default();
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e, ValidationError::NondeterministicOperation { .. })),
        "{errors:?}"
    );
}

#[test]
fn store_policies_are_data_not_validation_errors() {
    let t = metal();
    let store = Stmt::Store {
        target: buf("out", lit(0)),
        value: Expr::load(
            buf("in", lit(0)),
            AccessWidth::W4,
            radix_kir::AlignFact::Element,
        ),
        width: AccessWidth::W4,
        policy: StorePolicy::Saturating,
        align: radix_kir::AlignFact::Element,
    };
    ok(&program(&t, io_params(), vec![store]), &t);
}

fn record_params() -> Vec<Param> {
    use radix_kir::types::{Field, Record, Type};
    let mut params = io_params();
    params.push(Param::Scalar {
        name: "p".into(),
        ty: Type::Record(Record {
            name: "pair".into(),
            size: 8,
            align: 4,
            fields: vec![
                Field {
                    name: "a".into(),
                    offset: 0,
                    ty: Type::Scalar(ScalarType::F32),
                },
                Field {
                    name: "b".into(),
                    offset: 4,
                    ty: Type::Scalar(ScalarType::U32),
                },
            ],
        }),
    });
    params
}

fn field_stmt(param: &str, field: &str) -> Stmt {
    Stmt::Let {
        var: v(0),
        value: radix_kir::build::expr::field_of(param, field),
    }
}

/// A record parameter is read by field: a field it has is valid, and a record
/// or field it does not have is refused by name.
#[test]
fn a_record_parameter_is_read_by_a_field_it_has() {
    let t = metal();
    ok(
        &program(&t, record_params(), vec![field_stmt("p", "a")]),
        &t,
    );
    ok(
        &program(&t, record_params(), vec![field_stmt("p", "b")]),
        &t,
    );
    let errors = errors_of(
        &program(&t, record_params(), vec![field_stmt("p", "c")]),
        &t,
    );
    assert!(
        matches!(
            &errors[0],
            ValidationError::UnknownName {
                kind: "record field",
                ..
            }
        ),
        "{errors:?}"
    );
    let errors = errors_of(
        &program(&t, record_params(), vec![field_stmt("q", "a")]),
        &t,
    );
    assert!(
        matches!(
            &errors[0],
            ValidationError::UnknownName {
                kind: "record parameter",
                ..
            }
        ),
        "{errors:?}"
    );
}

/// The whole record is not a value: reading it as a scalar is refused.
#[test]
fn a_record_parameter_is_not_read_as_a_scalar() {
    let t = metal();
    let whole = Stmt::Let {
        var: v(0),
        value: Expr::ScalarOf("p".into()),
    };
    assert!(
        validate(&program(&t, record_params(), vec![whole]), &t).is_err(),
        "a record parameter read whole must be refused"
    );
}

// ---- Routine stages: the table, determinism, and the one-invocation launch ----

use radix_kir::program::{RoutineCall, RoutineOp, RoutineOpKind, StageSpan};
use radix_kir::target::accelerate_routines;

fn gemm_call() -> RoutineCall {
    RoutineCall {
        name: "gemm_f32".into(),
        params: vec![
            Param::buffer("left", ScalarType::F32, Access::Read),
            Param::buffer("right", ScalarType::F32, Access::Read),
            Param::buffer("out", ScalarType::F32, Access::Write),
        ],
        op: RoutineOp::Gemm {
            left: "left".into(),
            right: "right".into(),
            out: "out".into(),
            m: Size::lit(4),
            k: Size::lit(4),
            n: Size::lit(4),
        },
    }
}

fn routine_program(target: &Target, grid: u64, span: StageSpan, deterministic: bool) -> Program {
    let mut builder = ProgramBuilder::new("gemm", target, KernelTier::Default);
    if deterministic {
        builder.determinism(Determinism::Deterministic);
    }
    builder.routine(gemm_call(), Launch::linear(Size::lit(1), Size::lit(grid)));
    builder.span(span);
    builder.build()
}

fn cranelift_with_rows() -> Target {
    let mut target = Target::cranelift();
    target.routines = accelerate_routines();
    target
}

#[test]
fn a_routine_with_no_table_row_is_refused_by_name() {
    let t = Target::cranelift();
    let p = routine_program(&t, 1, StageSpan::default(), false);
    let errors = errors_of(&p, &t);
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ValidationError::RoutineUnavailable {
                op: RoutineOpKind::Gemm,
                elem: Some(ScalarType::F32),
                ..
            }
        )),
        "{errors:#?}"
    );
}

#[test]
fn a_routine_in_a_deterministic_program_is_refused_by_name() {
    let t = cranelift_with_rows();
    let p = routine_program(&t, 1, StageSpan::default(), true);
    let errors = errors_of(&p, &t);
    assert!(
        errors
            .iter()
            .any(|e| matches!(e, ValidationError::RoutineNotDeterministic { .. })),
        "{errors:#?}"
    );
    // Bounded determinism with the same row is accepted, which also shows
    // the kernel-body checks (ownership, typing, uniformity) skip a routine.
    ok(&routine_program(&t, 1, StageSpan::default(), false), &t);
}

#[test]
fn a_routine_launch_must_be_one_host_invocation() {
    let t = cranelift_with_rows();
    let wide = routine_program(&t, 4, StageSpan::default(), false);
    let errors = errors_of(&wide, &t);
    assert!(
        matches!(errors[0], ValidationError::RoutineLaunch { .. }),
        "{errors:#?}"
    );
    let split = routine_program(&t, 1, StageSpan::Replicate, false);
    let errors = errors_of(&split, &t);
    assert!(
        matches!(errors[0], ValidationError::RoutineLaunch { .. }),
        "{errors:#?}"
    );
}

#[test]
fn a_routine_operand_that_names_no_buffer_is_refused_by_name() {
    let t = cranelift_with_rows();
    let mut call = gemm_call();
    call.params.remove(2); // `out` is no longer a declared buffer
    let mut b = ProgramBuilder::new("gemm", &t, KernelTier::Default);
    b.routine(call, Launch::linear(Size::lit(1), Size::lit(1)));
    let p = b.build();
    let errors = errors_of(&p, &t);
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ValidationError::UnknownName {
                kind: "routine buffer",
                ..
            }
        )),
        "{errors:#?}"
    );
}
