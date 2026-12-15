//! Accuracy sweeps shared by the function tests.
#![allow(dead_code, reason = "each test binary uses a subset")]

pub mod bigref;

use radix_kir_math::Function;
use radix_kir_math::eval::Evaluator;
use radix_kir_math::ir::{Prog, Ty};
use std::sync::atomic::{AtomicU64, Ordering};

/// The spacing of `f32` values around `x` (`x` finite, nonzero or zero).
pub fn ulp_f32(x: f64) -> f64 {
    let x = x.abs();
    if x < f64::from(f32::MIN_POSITIVE) {
        return f64::from(f32::from_bits(1));
    }
    let exponent = x.log2().floor() as i32;
    // Guard the log2 rounding at exact powers of two.
    let exponent = if 2f64.powi(exponent + 1) <= x {
        exponent + 1
    } else if 2f64.powi(exponent) > x {
        exponent - 1
    } else {
        exponent
    };
    2f64.powi(exponent - 23)
}

/// The error of `got` against the exact `want`, in ulps of `want`. A NaN or
/// infinity must match exactly (`inf` is `2^128` for a finite `want`).
pub fn error_ulps(got: f32, want: f64) -> f64 {
    if want.is_nan() {
        return if got.is_nan() { 0.0 } else { f64::INFINITY };
    }
    if want.is_infinite() {
        return if f64::from(got) == want {
            0.0
        } else {
            f64::INFINITY
        };
    }
    if got.is_nan() {
        return f64::INFINITY;
    }
    // A true value past the overflow threshold must give infinity (and the
    // finite maximum below it is correct to the last bit).
    if want.abs() > f64::from(f32::MAX) && got == want as f32 {
        return 0.0;
    }
    let got = if got.is_infinite() {
        f64::from(got.signum()) * 2f64.powi(128)
    } else {
        f64::from(got)
    };
    // The ulp of a result that rounds to zero or to the smallest subnormal
    // is the subnormal spacing; otherwise it is the spacing at the true value.
    (got - want).abs() / ulp_f32(want)
}

#[derive(Debug, Clone, Copy)]
pub struct Worst {
    pub ulps: f64,
    pub input: f32,
    pub got: f32,
}

/// Run `prog` over `inputs(i)` for `i in 0..count` on every core and return
/// the worst error against `reference`.
pub fn sweep(
    prog: &Prog,
    count: u64,
    inputs: impl Fn(u64) -> f32 + Sync,
    reference: impl Fn(f32) -> f64 + Sync,
) -> Worst {
    assert_eq!(prog.inputs, [Ty::F32]);
    let threads = std::thread::available_parallelism().map_or(4, usize::from) as u64;
    let next = AtomicU64::new(0);
    let chunk = 1 << 16;
    let mut worst = Worst {
        ulps: 0.0,
        input: 0.0,
        got: 0.0,
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut eval = Evaluator::new();
                    let mut local = Worst {
                        ulps: 0.0,
                        input: 0.0,
                        got: 0.0,
                    };
                    loop {
                        let start = next.fetch_add(chunk, Ordering::Relaxed);
                        if start >= count {
                            return local;
                        }
                        for i in start..(start + chunk).min(count) {
                            let x = inputs(i);
                            let got = eval.f32(prog, x);
                            let e = error_ulps(got, reference(x));
                            if e > local.ulps || (e.is_infinite() && local.ulps.is_finite()) {
                                local = Worst {
                                    ulps: e,
                                    input: x,
                                    got,
                                };
                            }
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            let local = handle.join().unwrap();
            if local.ulps > worst.ulps {
                worst = local;
            }
        }
    });
    worst
}

/// `count` bit patterns spread evenly over all 2^32, as `f32`.
pub fn strided(count: u64) -> impl Fn(u64) -> f32 + Sync {
    // A stride coprime to 2^32 visits distinct patterns that cover every
    // exponent and both signs.
    let stride = (u64::from(u32::MAX) / count) | 1;
    move |i| f32::from_bits((i.wrapping_mul(stride) & 0xffff_ffff) as u32)
}

pub fn exhaustive(i: u64) -> f32 {
    f32::from_bits(i as u32)
}

pub fn reference(function: Function) -> fn(f32) -> f64 {
    match function {
        Function::Exp => |x| f64::from(x).exp(),
        Function::Exp2 => |x| f64::from(x).exp2(),
        Function::Log => |x| f64::from(x).ln(),
        Function::Log2 => |x| f64::from(x).log2(),
        Function::Sin => |x| f64::from(x).sin(),
        Function::Cos => |x| f64::from(x).cos(),
        Function::Tanh => |x| f64::from(x).tanh(),
        Function::Erf => |x| erf_reference(f64::from(x)),
        Function::Pow | Function::Atan2 => panic!("{} takes two arguments", function.name()),
        Function::Rsqrt => |x| 1.0 / f64::from(x).sqrt(),
    }
}

/// Run the strided sample (or all 2^32 inputs when `full`) and assert the
/// documented bound.
pub fn check(function: Function, full: bool) {
    let prog = function.expand_f32();
    let bound = radix_kir_math::bound(function, Ty::F32).expect("a documented bound");
    let (count, worst) = if full {
        let count = 1u64 << 32;
        (count, sweep(&prog, count, exhaustive, reference(function)))
    } else {
        let count = 1u64 << 21;
        (
            count,
            sweep(&prog, count, strided(count), reference(function)),
        )
    };
    eprintln!(
        "{} f32: max {:.4} ulp over {} inputs (bound {}), worst x = {:e} ({:#010x}) got {:e}",
        function.name(),
        worst.ulps,
        count,
        bound.ulps,
        worst.input,
        worst.input.to_bits(),
        worst.got
    );
    assert!(
        worst.ulps <= f64::from(bound.ulps),
        "{}: {} ulp at {:e}",
        function.name(),
        worst.ulps,
        worst.input
    );
}

/// `erf` in `f64`, to about 1e-13 relative: the Maclaurin series below 2.5, and
/// one minus the continued fraction for `erfc` above.
pub fn erf_reference(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x < 0.0 {
        return -erf_reference(-x);
    }
    if x >= 6.0 {
        return 1.0;
    }
    let two_over_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();
    if x < 2.5 {
        let mut sum = 0.0;
        let mut power = x; // x^(2n+1) / n!, with the sign folded in
        for n in 0..200 {
            let term = power / f64::from(2 * n + 1);
            sum += term;
            if term.abs() < 1e-22 * sum.abs() && n > 2 {
                break;
            }
            power *= -x * x / f64::from(n + 1);
        }
        return two_over_sqrt_pi * sum;
    }
    // erfc(x) = exp(-x^2) / sqrt(pi) * 1 / (x + (1/2) / (x + 1 / (x + (3/2) / (x + ...)))).
    let mut fraction = x;
    for k in (1..=120).rev() {
        fraction = x + (f64::from(k) / 2.0) / fraction;
    }
    let erfc = (-x * x).exp() / std::f64::consts::PI.sqrt() / fraction;
    1.0 - erfc
}
