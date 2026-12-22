//! CFG allocation: joins, backedges, identity edge copies and inactive-lane interference.
use crate::ir::*;
use crate::ir_test::{block, edge, scalar, v};
use crate::reg::{Access::*, Bank::*, Operand, Register, Type};
use crate::regalloc::{AllocError, allocate};
use crate::regalloc_test::{param, r, selected, verified};
use crate::target::TargetProfile;
use crate::verify::verify;
use crate::verify_phys;

fn bool() -> Type {
    Type::ScalarBool
}

/// `x` is live across a two-arm branch; each arm passes its own value to the join.
fn diamond(profile: TargetProfile) -> Module {
    let s = scalar();
    Module {
        stage: Stage::Virtual,
        profile,
        kernels: vec![Kernel {
            name: "diamond".into(),
            blocks: vec![
                block(
                    0,
                    vec![param(0, s)],
                    vec![selected("test", vec![v(1, bool(), Def), v(0, s, Use)])],
                    Terminator::BranchIf {
                        condition: v(1, bool(), Use),
                        then_edge: edge(1, vec![]),
                        else_edge: edge(2, vec![]),
                    },
                ),
                block(
                    1,
                    vec![],
                    vec![selected("then-arm", vec![v(2, s, Def), v(0, s, Use)])],
                    Terminator::Branch(edge(3, vec![v(2, s, Use)])),
                ),
                block(
                    2,
                    vec![],
                    vec![selected("else-arm", vec![v(3, s, Def), v(0, s, Use)])],
                    Terminator::Branch(edge(3, vec![v(3, s, Use)])),
                ),
                block(
                    3,
                    vec![param(4, s)],
                    vec![selected(
                        "join",
                        vec![v(5, s, Def), v(4, s, Use), v(0, s, Use)],
                    )],
                    Terminator::Return,
                ),
            ],
        }],
    }
}

/// The header's parameter receives the entry value and the body's next value.
fn counted_loop(profile: TargetProfile) -> Module {
    let s = scalar();
    Module {
        stage: Stage::Virtual,
        profile,
        kernels: vec![Kernel {
            name: "loop".into(),
            blocks: vec![
                block(
                    0,
                    vec![],
                    vec![selected("init", vec![v(0, s, Def)])],
                    Terminator::Branch(edge(1, vec![v(0, s, Use)])),
                ),
                block(
                    1,
                    vec![param(1, s)],
                    vec![
                        selected("test", vec![v(3, bool(), Def), v(1, s, Use)]),
                        selected("step", vec![v(2, s, Def), v(1, s, Use)]),
                    ],
                    Terminator::BranchIf {
                        condition: v(3, bool(), Use),
                        then_edge: edge(1, vec![v(2, s, Use)]),
                        else_edge: edge(2, vec![]),
                    },
                ),
                block(2, vec![], vec![], Terminator::Return),
            ],
        }],
    }
}

/// `x` is live across a two-arm branch whose join takes no parameters.
fn fork(profile: TargetProfile) -> Module {
    let s = scalar();
    let mut m = diamond(profile);
    m.kernels[0].blocks[1].terminator = Some(Terminator::Branch(edge(3, vec![])));
    m.kernels[0].blocks[2].terminator = Some(Terminator::Branch(edge(3, vec![])));
    m.kernels[0].blocks[3].params.clear();
    m.kernels[0].blocks[3].instructions = vec![selected("join", vec![v(5, s, Def), v(0, s, Use)])];
    m
}

fn def(module: &Module, block: usize, inst: usize) -> Register {
    module.kernels[0].blocks[block].instructions[inst].operands[0].reg
}
fn live_in(module: &Module, block: usize) -> Register {
    module.kernels[0].blocks[block].params[0].reg
}

#[test]
fn joins_and_backedges_allocate_on_both_wave_widths() {
    for profile in [TargetProfile::gfx942(), TargetProfile::wave32()] {
        for module in [
            diamond(profile.clone()),
            fork(profile.clone()),
            counted_loop(profile.clone()),
        ] {
            let a = allocate(&module).unwrap();
            assert_eq!(a, allocate(&module).unwrap());
            verified(&a);
            verify(&a.physical).unwrap();
        }
    }
}

#[test]
fn join_parameter_shares_its_location_with_both_arms() {
    let a = allocate(&diamond(TargetProfile::gfx942())).unwrap();
    let then = def(&a.physical, 1, 0);
    let else_ = def(&a.physical, 2, 0);
    let join = a.physical.kernels[0].blocks[3].params[0].reg;
    assert_eq!(then, else_);
    assert_eq!(then, join);
    // The value live across both arms keeps its own register in every arm.
    let live = live_in(&a.physical, 0);
    assert_ne!(live, join);
}

#[test]
fn loop_carried_parameter_is_one_identity_parallel_copy() {
    let a = allocate(&counted_loop(TargetProfile::wave32())).unwrap();
    let init = def(&a.physical, 0, 0);
    let next = def(&a.physical, 1, 1);
    let header = a.physical.kernels[0].blocks[1].params[0].reg;
    assert_eq!(init, next);
    assert_eq!(init, header);
}

#[test]
fn an_arm_that_overwrites_an_inactive_lane_value_is_rejected() {
    let mut a = allocate(&fork(TargetProfile::gfx942())).unwrap();
    let live = live_in(&a.physical, 0);
    // The active lanes of the then-arm write the register that the else-arm's
    // inactive lanes still need at the join.
    a.physical.kernels[0].blocks[1].instructions[0].operands[0].reg = live;
    verify(&a.physical).unwrap();
    assert_eq!(
        verify_phys::verify(&a.legalized, &a.physical, &a.usage)
            .unwrap_err()
            .kind,
        "live-overlap"
    );
}

#[test]
fn a_backedge_that_erases_the_header_value_is_rejected() {
    let mut a = allocate(&counted_loop(TargetProfile::gfx942())).unwrap();
    // The step result is redirected to the test's condition register, so the
    // backedge no longer delivers the value the header's parameter expects.
    let cond = def(&a.physical, 1, 0);
    let Some(Terminator::BranchIf { then_edge, .. }) =
        &mut a.physical.kernels[0].blocks[1].terminator
    else {
        panic!("branch");
    };
    then_edge.args[0].reg = cond;
    verify(&a.physical).unwrap();
    assert_eq!(
        verify_phys::verify(&a.legalized, &a.physical, &a.usage)
            .unwrap_err()
            .kind,
        "edge-copy"
    );
}

#[test]
fn a_physical_edge_copy_between_two_registers_is_refused() {
    let s = scalar();
    let mut m = counted_loop(TargetProfile::wave32());
    m.kernels[0].blocks[0].instructions.clear();
    m.kernels[0].blocks[0].params = vec![crate::regalloc_test::pin(Scalar, 0, 1)];
    m.kernels[0].blocks[0].terminator = Some(Terminator::Branch(edge(
        1,
        vec![Operand {
            reg: r(Scalar, 0, 1),
            ..v(0, s, Use)
        }],
    )));
    m.kernels[0].blocks[1].params[0].reg = r(Scalar, 1, 1);
    m.kernels[0].blocks[1].instructions.clear();
    m.kernels[0].blocks[1].terminator = Some(Terminator::Branch(edge(2, vec![])));
    let err = allocate(&m).unwrap_err();
    assert!(
        matches!(&err, AllocError::InvalidIr(e) if e.kind == "edge-copy"),
        "{err:?}"
    );
}

#[test]
fn swapped_branch_targets_are_rejected_by_verify_phys() {
    let mut a = allocate(&counted_loop(TargetProfile::gfx942())).unwrap();
    let Some(Terminator::BranchIf {
        then_edge,
        else_edge,
        ..
    }) = &mut a.physical.kernels[0].blocks[1].terminator
    else {
        panic!("branch");
    };
    std::mem::swap(&mut then_edge.target, &mut else_edge.target);
    std::mem::swap(&mut then_edge.args, &mut else_edge.args);
    assert!(verify_phys::verify(&a.legalized, &a.physical, &a.usage).is_err());
}

#[test]
fn tampered_branch_condition_register_is_rejected_by_verify_phys() {
    let mut a = allocate(&counted_loop(TargetProfile::gfx942())).unwrap();
    let Some(Terminator::BranchIf { condition, .. }) =
        &mut a.physical.kernels[0].blocks[1].terminator
    else {
        panic!("branch");
    };
    condition.reg = r(Scalar, 9, 1);
    assert!(verify_phys::verify(&a.legalized, &a.physical, &a.usage).is_err());
}

#[test]
fn mismatched_branch_terminator_kind_is_rejected_by_verify_phys() {
    let mut a = allocate(&counted_loop(TargetProfile::gfx942())).unwrap();
    let Some(Terminator::BranchIf {
        then_edge,
        else_edge,
        ..
    }) = a.physical.kernels[0].blocks[1].terminator.take()
    else {
        panic!("branch");
    };
    a.physical.kernels[0].blocks[1].terminator = Some(Terminator::BranchExecZero {
        zero: then_edge,
        nonzero: else_edge,
    });
    assert_eq!(
        verify_phys::verify(&a.legalized, &a.physical, &a.usage)
            .unwrap_err()
            .kind,
        "allocation-shape"
    );
}
