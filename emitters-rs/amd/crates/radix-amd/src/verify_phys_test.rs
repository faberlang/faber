use crate::ir_test::{scalar, v};
use crate::legalize_test::literal;
use crate::reg::{Access::*, Bank::*};
use crate::regalloc::{Allocation, allocate};
use crate::regalloc_test::{
    first_mut, param, pin, preg, program, r, selected, tuple, use_pin, verified,
};
use crate::target::{AccumAlias, TargetProfile};
use crate::{verify, verify_phys};

fn rejected(a: &Allocation, kind: &str) {
    assert_eq!(
        verify_phys::verify(&a.legalized, &a.physical, &a.usage)
            .unwrap_err()
            .kind,
        kind
    );
}

#[test]
fn rejects_partially_overlapping_live_tuples_even_if_each_operand_is_valid() {
    let v4 = tuple(Vector, 4);
    let v2 = tuple(Vector, 2);
    let mut a = allocate(&program(
        TargetProfile::gfx942(),
        vec![],
        vec![
            selected("quad", vec![v(0, v4, Def)]),
            selected("pair", vec![v(1, v2, Def)]),
            selected("consume", vec![v(0, v4, Use), v(1, v2, Use)]),
        ],
    ))
    .unwrap();
    let block = first_mut(&mut a.physical);
    block.instructions[1].operands[0].reg = r(Vector, 2, 2);
    block.instructions[2].operands[1].reg = r(Vector, 2, 2);
    verify::verify(&a.physical).unwrap();
    rejected(&a, "live-overlap");
}

#[test]
fn rejects_two_simultaneous_definitions_even_without_later_reads() {
    let v2 = tuple(Vector, 2);
    let v4 = tuple(Vector, 4);
    let mut a = allocate(&program(
        TargetProfile::wave32(),
        vec![],
        vec![selected("two_results", vec![v(0, v2, Def), v(1, v4, Def)])],
    ))
    .unwrap();
    first_mut(&mut a.physical).instructions[0].operands[1].reg = r(Vector, 0, 4);
    verify::verify(&a.physical).unwrap();
    rejected(&a, "live-overlap");
}

#[test]
fn rejects_broken_tie_or_erased_constraint() {
    let v2 = tuple(Vector, 2);
    let mut def = v(1, v2, Def);
    def.tied = Some(1);
    let mut a = allocate(&program(
        TargetProfile::wave32(),
        vec![param(0, v2)],
        vec![selected("v_two_address", vec![def, v(0, v2, Use)])],
    ))
    .unwrap();
    first_mut(&mut a.physical).instructions[0].operands[0].reg = r(Vector, 2, 2);
    a.usage[0].vgprs = 4;
    rejected(&a, "tied-operand");
    first_mut(&mut a.physical).instructions[0].operands[0].tied = None;
    rejected(&a, "allocation-shape");
}

#[test]
fn rejects_changed_abi_or_fixed_location_even_if_no_interference() {
    let mut def = v(0, scalar(), Def);
    def.fixed = Some(preg(Scalar, 4, 1));
    let a = allocate(&program(
        TargetProfile::wave32(),
        vec![pin(Scalar, 2, 1)],
        vec![selected("fixed", vec![def])],
    ))
    .unwrap();
    let mut wrong_abi = a.clone();
    first_mut(&mut wrong_abi.physical).params[0] = pin(Scalar, 1, 1);
    rejected(&wrong_abi, "fixed-register");
    let mut wrong_fixed = a;
    first_mut(&mut wrong_fixed.physical).instructions[0].operands[0].reg = r(Scalar, 3, 1);
    rejected(&wrong_fixed, "fixed-register");
}

#[test]
fn rejects_under_reported_counts_for_each_bank_and_unused_abi_inputs() {
    let a = allocate(&program(
        TargetProfile::gfx942(),
        vec![pin(Scalar, 4, 4), pin(Vector, 4, 2), pin(Accum, 8, 8)],
        vec![],
    ))
    .unwrap();
    assert_eq!(
        (a.usage[0].sgprs, a.usage[0].vgprs, a.usage[0].agprs),
        (8, 6, 16)
    );
    for shrink in [
        |a: &mut Allocation| a.usage[0].sgprs -= 1,
        |a: &mut Allocation| a.usage[0].vgprs -= 1,
        |a: &mut Allocation| a.usage[0].agprs -= 1,
    ] {
        let mut bad = a.clone();
        shrink(&mut bad);
        rejected(&bad, "register-high-water");
    }
}

#[test]
fn checks_live_aliases_at_the_reported_shared_pool_offset() {
    let v4 = tuple(Vector, 4);
    let a4 = tuple(Accum, 4);
    let mut vec = v(0, v4, Def);
    vec.fixed = Some(preg(Vector, 4, 4));
    let mut a = allocate(&program(
        TargetProfile::gfx942(),
        vec![],
        vec![
            selected("vector", vec![vec]),
            selected("accum", vec![v(1, a4, Def)]),
            selected("consume", vec![v(0, v4, Use), v(1, a4, Use)]),
        ],
    ))
    .unwrap();
    assert_eq!((a.usage[0].vgprs, a.usage[0].agprs), (8, 4));
    verified(&a);
    // With this claimed VGPR count, a[0:3] shares units with v[4:7].
    a.usage[0].vgprs = 4;
    rejected(&a, "live-overlap");
    for m in [&mut a.legalized, &mut a.physical] {
        m.profile.accum.as_mut().unwrap().alias = AccumAlias::Separate;
    }
    rejected(&a, "register-high-water");
}

#[test]
fn independently_rejects_sgpr_literal_and_shared_port_oversubscription() {
    let mut profile = TargetProfile::wave32();
    profile.valu_sgpr_ports = 2;
    profile.valu_literal_ports = 2;
    profile.valu_constant_bus_ports = 2;
    let sgpr = [v(0, scalar(), Use), v(1, scalar(), Use)];
    for (sources, caps) in [
        (sgpr.to_vec(), (1, 2, 2)),
        (vec![literal(1), literal(0x1234_5678)], (2, 1, 2)),
        (vec![sgpr[0].clone(), literal(42)], (1, 1, 1)),
    ] {
        let mut a = allocate(&program(
            profile.clone(),
            vec![param(0, scalar()), param(1, scalar())],
            vec![selected(
                "v_two_sources",
                [vec![v(2, tuple(Vector, 1), Def)], sources].concat(),
            )],
        ))
        .unwrap();
        assert_eq!(a.physical.kernels[0].blocks[0].instructions.len(), 1);
        for m in [&mut a.legalized, &mut a.physical] {
            (
                m.profile.valu_sgpr_ports,
                m.profile.valu_literal_ports,
                m.profile.valu_constant_bus_ports,
            ) = caps;
        }
        verify::verify(&a.physical).unwrap();
        rejected(&a, "valu-ports");
    }
}

#[test]
fn rejects_clobbered_unit_of_a_precolored_subtuple() {
    let mut a = allocate(&program(
        TargetProfile::wave32(),
        vec![pin(Scalar, 0, 4)],
        vec![
            selected("temporary", vec![v(0, scalar(), Def)]),
            selected("consume", vec![use_pin(&pin(Scalar, 2, 2))]),
        ],
    ))
    .unwrap();
    first_mut(&mut a.physical).instructions[0].operands[0].reg = r(Scalar, 3, 1);
    verify::verify(&a.physical).unwrap();
    rejected(&a, "live-overlap");
}

#[test]
fn rejects_partially_undefined_physical_reads() {
    use crate::regalloc::AllocError;

    let quad = pin(Scalar, 0, 4);
    let mut a = allocate(&program(
        TargetProfile::wave32(),
        vec![quad.clone()],
        vec![selected("consume", vec![use_pin(&quad)])],
    ))
    .unwrap();
    for module in [&mut a.legalized, &mut a.physical] {
        first_mut(module).params[0] = pin(Scalar, 0, 2);
    }
    assert!(
        matches!(allocate(&a.legalized), Err(AllocError::InvalidIr(e)) if e.kind == "undefined-physical")
    );
    rejected(&a, "undefined-physical");
}

#[test]
fn rejects_an_aliased_bank_clobber_of_an_explicit_subtuple() {
    let mut clobber = use_pin(&pin(Accum, 0, 1));
    clobber.access = Def;
    let mut a = allocate(&program(
        TargetProfile::gfx942(),
        vec![pin(Vector, 4, 4)],
        vec![
            selected("clobber", vec![clobber]),
            selected("consume", vec![use_pin(&pin(Vector, 4, 2))]),
        ],
    ))
    .unwrap();
    // Under-reporting VGPRs maps a0 onto v4; that write cannot redefine v4 in the source.
    a.usage[0].vgprs = 4;
    rejected(&a, "live-overlap");
}
