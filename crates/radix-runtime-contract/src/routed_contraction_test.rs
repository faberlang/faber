use super::*;

#[test]
fn routed_contraction_reference_and_guards() {
    let plan = RoutedPlan::validate(&[2, 2, 2], &[2, 3], &[2, 3], &[2, 2]).unwrap();
    let bank = [1., 0., 0., 1., 2., 0., 0., 3.];
    let x = [2., 4., 1., 2.];
    let gates = [1., 0.5, 1., 2., 1., 1.];
    let ids = [1, 0, 1, 0, 1, 0];
    let mut out = [0.; 4];
    let run = |ids: &[i64], gates: &[f64], out: &mut [f64]| {
        execute_routed_contraction_into(
            &plan,
            out,
            |i| bank.get(i).copied(),
            |i| ids.get(i).copied(),
            |i| gates.get(i).copied(),
            |i| x.get(i).copied(),
        )
    };
    run(&ids, &gates, &mut out).unwrap();
    assert_eq!(out, [9., 26., 5., 12.]);
    for bad in [-1, 2, 3] {
        let mut invalid = ids;
        invalid[1] = bad;
        let mut zero_gate = gates;
        zero_gate[1] = 0.;
        assert_eq!(run(&invalid, &zero_gate, &mut out), Err(ERR_ROUTED_ID));
    }
    for shape in [
        [0, 2, 2, 2, 2],
        [2, 0, 2, 2, 2],
        [2, 2, 0, 2, 2],
        [2, 2, 2, 0, 2],
        [2, 2, 2, 2, 0],
    ] {
        let [e, t, k, o, i] = shape;
        assert!(RoutedPlan::validate(&[e, o, i], &[t, k], &[t, k], &[t, i]).is_err());
    }
}

#[test]
fn routed_contraction_fixture_for_both_float_carriers() {
    let plan = RoutedPlan::validate(&[2, 2, 2], &[2, 1], &[2, 1], &[2, 2]).unwrap();
    let bank32 = [4_f32, 4.5, 12., 4., 0., 0., 0., 0.];
    let x32 = [1_f32, 0., 0., 1.];
    let gates32 = [1_f32, 1.];
    let ids = [0_u32, 0];
    let bank64 = bank32.map(f64::from);
    let x64 = x32.map(f64::from);
    let gates64 = gates32.map(f64::from);
    let mut out32 = [0_f32; 4];
    execute_routed_contraction_f32_into(
        &plan,
        &mut out32,
        |i| bank32.get(i).copied(),
        |i| ids.get(i).copied().map(i64::from),
        |i| gates32.get(i).copied(),
        |i| x32.get(i).copied(),
    )
    .unwrap();
    assert_eq!(out32, [4., 12., 4.5, 4.]);
    let mut out64 = [0_f64; 4];
    execute_routed_contraction_into(
        &plan,
        &mut out64,
        |i| bank64.get(i).copied(),
        |i| ids.get(i).copied().map(i64::from),
        |i| gates64.get(i).copied(),
        |i| x64.get(i).copied(),
    )
    .unwrap();
    assert_eq!(out64, [4., 12., 4.5, 4.]);
}

#[test]
fn routed_contraction_f32_rounds_each_accumulation() {
    let plan = RoutedPlan::validate(&[1, 1, 3], &[1, 1], &[1, 1], &[1, 3]).unwrap();
    let bank = [16_777_216.0_f32, 1.0, -16_777_216.0];
    let mut out = [f32::NAN];
    execute_routed_contraction_f32_into(
        &plan,
        &mut out,
        |i| bank.get(i).copied(),
        |_| Some(0),
        |_| Some(1.0),
        |_| Some(1.0),
    )
    .unwrap();
    assert_eq!(out, [0.0]);
}
