use radix_kir::validate;
use radix_kir::{ScalarType, Target};
use radix_kir_lower::logsumexp::build;
use radix_kir_oracle::{Buffer, Memory, run};

#[test]
fn online_logsumexp_extreme_rows() {
    let target = Target::cranelift();
    let program = build(5, 3, &target).unwrap();
    validate(&program, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer(
            "input",
            Buffer::from_f32(&[
                1000.0,
                1000.0,
                999.0,
                -1000.0,
                -1001.0,
                -1002.0,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::INFINITY,
                1.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                0.0,
                0.0,
            ]),
        )
        .with_buffer("output", Buffer::zeroed(ScalarType::F32, 5));
    run(&program, &mut memory).unwrap();
    let out = memory.buffer("output").unwrap().f32s();
    assert!((out[0] - (1000.0 + (2.0_f32 + (-1.0_f32).exp()).ln())).abs() < 1e-4);
    assert!(
        (out[1] - (-1000.0 + (1.0_f32 + (-1.0_f32).exp() + (-2.0_f32).exp()).ln())).abs() < 1e-4
    );
    assert_eq!(out[2], f32::NEG_INFINITY);
    assert_eq!(out[3], f32::INFINITY);
    assert!((out[4] - 2.0_f32.ln()).abs() < 1e-6);
}

#[test]
fn online_logsumexp_nan_and_infinity() {
    let target = Target::cranelift();
    let program = build(4, 2, &target).unwrap();
    validate(&program, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer(
            "input",
            Buffer::from_f32(&[
                f32::NAN,
                f32::INFINITY,
                f32::INFINITY,
                f32::NAN,
                f32::NAN,
                1.0,
                f32::INFINITY,
                f32::INFINITY,
            ]),
        )
        .with_buffer("output", Buffer::zeroed(ScalarType::F32, 4));
    run(&program, &mut memory).unwrap();
    let out = memory.buffer("output").unwrap().f32s();
    assert!(out[0].is_nan());
    assert!(out[1].is_nan());
    assert!(out[2].is_nan());
    assert_eq!(out[3], f32::INFINITY);
}

#[test]
fn online_logsumexp_validates_device_programs() {
    for target in [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ] {
        let program = build(2, 3, &target).unwrap();
        validate(&program, &target).unwrap();
        let strided = radix_kir_lower::logsumexp::build_strided(2, 3, 4, &target).unwrap();
        validate(&strided, &target).unwrap();
        let vjp = radix_kir_lower::logsumexp::build_vjp_strided(2, 3, 4, &target).unwrap();
        validate(&vjp, &target).unwrap();
    }
}

#[test]
fn online_logsumexp_refuses_empty_dimensions() {
    let target = Target::cranelift();
    assert!(build(0, 3, &target).is_err());
    assert!(build(1, 0, &target).is_err());
    assert!(build(u32::MAX, u32::MAX, &target).is_err());
}

#[test]
fn online_logsumexp_strided_axis() {
    use radix_kir_lower::logsumexp::build_strided;
    let target = Target::cranelift();
    let program = build_strided(2, 3, 2, &target).unwrap();
    validate(&program, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer(
            "input",
            Buffer::from_f32(&[
                1000., 0., 1000., 1., 999., 2., -1000., 4., -1001., 4., -1002., 4.,
            ]),
        )
        .with_buffer("output", Buffer::zeroed(ScalarType::F32, 4));
    run(&program, &mut memory).unwrap();
    let out = memory.buffer("output").unwrap().f32s();
    assert!((out[0] - (1000. + (2. + (-1.0_f32).exp()).ln())).abs() < 1e-4);
    assert!((out[1] - (2. + (1. + (-1.0_f32).exp() + (-2.0_f32).exp()).ln())).abs() < 1e-6);
    assert!((out[2] - (-1000. + (1. + (-1.0_f32).exp() + (-2.0_f32).exp()).ln())).abs() < 1e-4);
    assert!((out[3] - (4. + 3.0_f32.ln())).abs() < 1e-6);
    assert!(build_strided(2, 3, 0, &target).is_err());
    assert!(build_strided(u32::MAX, 1, 2, &target).is_err());
}

#[test]
fn online_logsumexp_vjp_strided() {
    use radix_kir_lower::logsumexp::build_vjp_strided;
    let target = Target::cranelift();
    let program = build_vjp_strided(2, 3, 2, &target).unwrap();
    validate(&program, &target).unwrap();
    let x = [
        1000., 0., 1000., 1., 999., 2., -1000., 4., -1001., 4., -1002., 4.,
    ];
    let upstream = [2., -3., 0.5, 0.];
    let mut memory = Memory::new()
        .with_buffer("input", Buffer::from_f32(&x))
        .with_buffer("upstream", Buffer::from_f32(&upstream))
        .with_buffer("output", Buffer::zeroed(ScalarType::F32, x.len()));
    run(&program, &mut memory).unwrap();
    let out = memory.buffer("output").unwrap().f32s();
    for row in 0..4 {
        let offsets: Vec<_> = (0..3)
            .map(|col| (row / 2) * 6 + col * 2 + row % 2)
            .collect();
        let max = offsets
            .iter()
            .map(|&i| x[i])
            .fold(f32::NEG_INFINITY, f32::max);
        let denom: f32 = offsets.iter().map(|&i| (x[i] - max).exp()).sum();
        for &i in &offsets {
            let expected = upstream[row] * (x[i] - max).exp() / denom;
            assert!((out[i] - expected).abs() < 1e-6, "index {i}");
        }
    }
    assert!(build_vjp_strided(0, 3, 2, &target).is_err());
    assert!(build_vjp_strided(2, 0, 2, &target).is_err());
    assert!(build_vjp_strided(2, 3, 0, &target).is_err());
    assert!(build_vjp_strided(u32::MAX, 1, 2, &target).is_err());
}

#[test]
fn online_logsumexp_vjp_extreme_and_nonfinite() {
    let target = Target::cranelift();
    let program = radix_kir_lower::logsumexp::build_vjp_strided(3, 2, 1, &target).unwrap();
    let mut memory = Memory::new()
        .with_buffer(
            "input",
            Buffer::from_f32(&[f32::MAX, f32::MAX, f32::NAN, 1., f32::INFINITY, 1.]),
        )
        .with_buffer("upstream", Buffer::from_f32(&[2., 1., 1.]))
        .with_buffer("output", Buffer::zeroed(ScalarType::F32, 6));
    run(&program, &mut memory).unwrap();
    let out = memory.buffer("output").unwrap().f32s();
    assert_eq!(&out[..2], &[1., 1.]);
    assert!(out[2..].iter().all(|v| v.is_nan()));
}

#[test]
fn online_logsumexp_vjp_matches_primal_finite_difference() {
    use radix_kir_lower::logsumexp::{build_strided, build_vjp_strided};
    let target = Target::cranelift();
    let primal = build_strided(2, 2, 2, &target).unwrap();
    let vjp = build_vjp_strided(2, 2, 2, &target).unwrap();
    let input = [0.2_f32, -0.7, 1.1, 0.3, -1.2, 0.4, 0.8, -0.9];
    let upstream = [2.0_f32, -1.0, 0.5, 3.0];
    let mut memory = Memory::new()
        .with_buffer("input", Buffer::from_f32(&input))
        .with_buffer("upstream", Buffer::from_f32(&upstream))
        .with_buffer("output", Buffer::zeroed(ScalarType::F32, input.len()));
    run(&vjp, &mut memory).unwrap();
    let gradient = memory.buffer("output").unwrap().f32s();
    let objective = |x: &[f32]| {
        let mut memory = Memory::new()
            .with_buffer("input", Buffer::from_f32(x))
            .with_buffer("output", Buffer::zeroed(ScalarType::F32, upstream.len()));
        run(&primal, &mut memory).unwrap();
        memory
            .buffer("output")
            .unwrap()
            .f32s()
            .iter()
            .zip(upstream)
            .map(|(x, g)| x * g)
            .sum::<f32>()
    };
    for i in 0..input.len() {
        let mut plus = input;
        let mut minus = input;
        plus[i] += 0.001;
        minus[i] -= 0.001;
        let numerical = (objective(&plus) - objective(&minus)) / 0.002;
        assert!(
            (gradient[i] - numerical).abs() < 0.001,
            "index {i}: {} vs {numerical}",
            gradient[i]
        );
    }
}

#[test]
fn online_logsumexp_vjp_refuses_target_and_size_limits() {
    use radix_kir_lower::logsumexp::{build_strided, build_vjp_strided};
    let mut target = Target::cranelift();
    target.max_grid[0] = 3;
    assert!(build_strided(2, 1, 2, &target).is_err());
    assert!(build_vjp_strided(2, 1, 2, &target).is_err());
    target.max_grid[0] = u64::MAX;
    assert!(build_strided(u32::MAX, u32::MAX, 1, &target).is_err());
    assert!(build_vjp_strided(u32::MAX, u32::MAX, 1, &target).is_err());
    target.max_workgroup = 0;
    assert!(build_strided(1, 1, 1, &target).is_err());
    assert!(build_vjp_strided(1, 1, 1, &target).is_err());
}

#[path = "logsumexp/production.rs"]
mod production;
