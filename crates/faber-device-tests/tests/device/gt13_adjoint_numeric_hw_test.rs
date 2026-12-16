//! Numerically checks generated training adjoints and a bias-axis reduction on
//! small, non-square Metal shapes.
//!
//! The oracle below is an independent f64 reverse pass, not the sequential
//! Faber runner: it explicitly computes the tanh-GELU derivative, MSE scale,
//! matrix products, transpose products, and reductions. Inputs include
//! positive/negative preactivations and non-symmetric matrices.

use crate::package::clif_device::test_support::{
    ClifTestTarget, request, run_cpu_oracle, run_package,
};
use crate::package::mir::system_device_registry;
use faber_device_runtime::radix_device_core::error::E_DEVICE_NONE_ADMITTED;
use faber_device_runtime::radix_device_core::partition::MemoryBudget;
use faber_device_runtime::radix_device_core::registry::DeviceSelection;
use faber_device_runtime::radix_device_core::session::DeviceSession;
use std::path::{Path, PathBuf};

const X: [f64; 6] = [1.2, -0.7, 0.3, -1.1, 0.5, 2.0];
const W: [f64; 6] = [0.8, -0.4, 0.2, 1.3, -0.6, 0.9];
const B: [f64; 4] = [-0.15, 0.25, 0.35, -0.2];
const TARGET: [f64; 4] = [0.4, -0.8, 1.2, -0.3];
const ATOL: f64 = 2e-5;

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/gt13-adjoint-numeric")
}

fn metal_available() -> bool {
    let mut registry = system_device_registry();
    match DeviceSession::open(
        &mut registry,
        DeviceSelection::from_spelling("metal").expect("Metal selection spelling"),
        MemoryBudget::new(1 << 30),
    ) {
        Ok(session) => {
            drop(session);
            true
        }
        Err(error) if error.code == E_DEVICE_NONE_ADMITTED => {
            eprintln!("no Metal device: skipped ({error})");
            false
        }
        Err(error) => panic!("failed to open Metal device session: {error}"),
    }
}

fn run_on_reference(input: &Path) -> Vec<String> {
    run_cpu_oracle(input, &[])
}

fn run_on_metal(input: &Path) -> Vec<String> {
    run_package(request(input, ClifTestTarget::Metal, &[]))
        .into_stdout_or_err()
        .unwrap_or_else(|err| panic!("Metal run failed: {err}"))
}

#[derive(Debug)]
struct Reference {
    loss: f64,
    dx: [f64; 6],
    dw: [f64; 6],
    db: [f64; 4],
    dt: [f64; 4],
}

/// Hand-derived f64 reference for MSE(GELU(X⋅W + b), target).
fn reference() -> Reference {
    let mut residual = [0.0; 4];
    let mut gelu_grad = [0.0; 4];
    let alpha = (2.0 / std::f64::consts::PI).sqrt();
    let beta = 0.044715;
    let mut loss = 0.0;

    for row in 0..2 {
        for col in 0..2 {
            let mut preactivation = 0.0;
            for inner in 0..3 {
                preactivation += X[row * 3 + inner] * W[inner * 2 + col];
            }
            let at = row * 2 + col;
            preactivation += B[at];
            let t = alpha * (preactivation + beta * preactivation.powi(3));
            let tanh_t = t.tanh();
            let activated = 0.5 * preactivation * (1.0 + tanh_t);
            residual[at] = activated - TARGET[at];
            loss += residual[at] * residual[at] / 4.0;
            gelu_grad[at] = (2.0 * residual[at] / 4.0)
                * (0.5 * (1.0 + tanh_t)
                    + 0.5
                        * preactivation
                        * (1.0 - tanh_t * tanh_t)
                        * alpha
                        * (1.0 + 3.0 * beta * preactivation * preactivation));
        }
    }

    // Product adjoints are D⋅Wᵀ and Xᵀ⋅D; the exact-shape bias adjoint is D.
    let mut dx = [0.0; 6];
    let mut dw = [0.0; 6];
    let mut dt = [0.0; 4];
    for row in 0..2 {
        for inner in 0..3 {
            for col in 0..2 {
                dx[row * 3 + inner] += gelu_grad[row * 2 + col] * W[inner * 2 + col];
                dw[inner * 2 + col] += X[row * 3 + inner] * gelu_grad[row * 2 + col];
            }
        }
    }
    for at in 0..4 {
        // d/dtarget ((gelu - target)^2 / 4), including the mean reduction.
        dt[at] = -2.0 * residual[at] / 4.0;
    }
    Reference {
        loss,
        dx,
        dw,
        db: gelu_grad,
        dt,
    }
}

fn assert_values(lines: &[String], start: usize, expected: &[f64], operation: &str) {
    for (offset, want) in expected.iter().enumerate() {
        let index = start + offset;
        let text = lines
            .get(index)
            .unwrap_or_else(|| panic!("{operation}: missing output {index}"));
        let got: f64 = text
            .parse()
            .unwrap_or_else(|_| panic!("{operation}: output {index} is not numeric: {text:?}"));
        assert!(
            got.is_finite(),
            "{operation}: output {index} is not finite: {got}"
        );
        assert!(
            (got - want).abs() <= ATOL,
            "{operation}: output {index}: Metal {got}, f64 reference {want}, error {} > {ATOL}",
            (got - want).abs()
        );
    }
}

fn assert_route_values(got: &[String], expected: &[String], operation: &str) -> f64 {
    assert_eq!(got.len(), expected.len(), "{operation}: output count");
    let mut worst_error = 0.0_f64;
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        let got: f64 = got
            .parse()
            .unwrap_or_else(|_| panic!("{operation}: output {index} is not numeric: {got:?}"));
        let expected: f64 = expected.parse().unwrap_or_else(|_| {
            panic!("{operation}: reference output {index} is not numeric: {expected:?}")
        });
        let error = (got - expected).abs();
        worst_error = worst_error.max(error);
        let tolerance = radix_kir::KERNEL_ATOL + radix_kir::KERNEL_RTOL * expected.abs();
        assert!(
            got.is_finite() && error <= tolerance,
            "{operation}: output {index}: Metal {got}, reference route {expected}, error {error} > {tolerance}"
        );
    }
    worst_error
}

#[test]
fn gt13_adjoint_ops_match_independent_reference_on_metal() {
    if !metal_available() {
        return;
    }

    let lines = run_on_metal(&package());
    let route_reference = run_on_reference(&package());
    let expected = reference();
    assert_eq!(
        lines.len(),
        23,
        "loss, all adjoints, and the bias-axis reduction"
    );
    assert_eq!(
        route_reference.len(),
        lines.len(),
        "reference route output count"
    );

    // Check each generated adjoint against both the independent f64 reverse
    // pass and the package's sequential reference route. Keep these groups
    // separate so a missing or swapped gradient cannot hide in a flat output
    // comparison. The route bound is the neighbouring device-test tolerance.
    let groups = [
        (0..1, "mean/MSE reduction"),
        (1..7, "transpose and matmul adjoint for x"),
        (7..13, "transpose and matmul adjoint for w"),
        (13..17, "GELU derivative and elementwise bias adjoint"),
        (17..21, "elementwise square and mean/MSE adjoint"),
        (21..23, "bias row reduction"),
    ];
    let mut worst_route_error = 0.0_f64;
    for (range, operation) in groups {
        let reference_slice = &route_reference[range.clone()];
        let metal_slice = &lines[range.clone()];
        worst_route_error =
            worst_route_error.max(assert_route_values(metal_slice, reference_slice, operation));
        match range.start {
            0 => assert_values(metal_slice, 0, &[expected.loss], operation),
            1 => assert_values(metal_slice, 0, &expected.dx, operation),
            7 => assert_values(metal_slice, 0, &expected.dw, operation),
            13 => assert_values(metal_slice, 0, &expected.db, operation),
            17 => assert_values(metal_slice, 0, &expected.dt, operation),
            21 => assert_values(metal_slice, 0, &[0.875, 1.425], operation),
            _ => unreachable!("all output groups have a declared reference"),
        }
    }
    eprintln!("GT13 Metal/reference worst absolute error: {worst_route_error:.9e}");
}
