//! `f64` accuracy against a 256-bit fixed-point reference, on a dense random
//! sample (the bigint reference is too slow for 2^64 inputs), and the special
//! values against the host libm, which follows C99 Annex F.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_lossless,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    reason = "numerical test code moves bit patterns and compares floats exactly on purpose"
)]

mod common;

use common::bigref::{self, Value};
use radix_kir_math::eval::Evaluator;
use radix_kir_math::ir::Ty;
use radix_kir_math::{Function, bound};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// An input for `function`, drawn from a mix that reaches every binade the
/// function is interesting on.
fn draw(function: Function, rng: &mut Rng) -> f64 {
    match function {
        Function::Exp => match rng.next() % 4 {
            0 => (rng.unit() * 2.0 - 1.0) * 1455.0 * 0.5, // the whole range
            1 => rng.unit() * 2.0 - 1.0,
            2 => (rng.unit() * 2.0 - 1.0) * 2f64.powi(-((rng.next() % 60) as i32)),
            _ => (rng.unit() * 2.0 - 1.0) * 40.0,
        },
        Function::Exp2 => match rng.next() % 4 {
            0 => (rng.unit() * 2.0 - 1.0) * 1075.0,
            1 => rng.unit() * 2.0 - 1.0,
            2 => (rng.unit() * 2.0 - 1.0) * 2f64.powi(-((rng.next() % 60) as i32)),
            _ => (rng.unit() * 2.0 - 1.0) * 40.0,
        },
        Function::Log | Function::Log2 | Function::Rsqrt => match rng.next() % 4 {
            // Any positive double, subnormals included.
            0 => f64::from_bits(rng.next() & 0x7fef_ffff_ffff_ffff).max(f64::from_bits(1)),
            // Near one, where the logarithm is small.
            1 => 1.0 + (rng.unit() - 0.5) * 2f64.powi(-((rng.next() % 40) as i32)),
            2 => 2f64.powf((rng.unit() - 0.5) * 60.0),
            _ => rng.unit() * 4.0 + 1e-3,
        },
        _ => unreachable!("no f64 expansion"),
    }
}

fn reference(function: Function, x: f64) -> Value {
    match function {
        Function::Exp => bigref::exp(x),
        Function::Exp2 => bigref::exp2(x),
        Function::Log => bigref::ln(x),
        Function::Log2 => bigref::log2(x),
        Function::Rsqrt => bigref::rsqrt(x),
        _ => unreachable!(),
    }
}

fn check(function: Function, samples_per_thread: u64) {
    let prog = function.expand_f64().expect("an f64 expansion");
    assert_eq!(prog.inputs, [Ty::F64]);
    let limit = f64::from(bound(function, Ty::F64).expect("a bound").ulps);
    let threads = std::thread::available_parallelism().map_or(4, usize::from) as u64;
    let worst = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let prog = &prog;
                scope.spawn(move || {
                    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (t + 1).wrapping_mul(0xdead_beef));
                    let mut eval = Evaluator::new();
                    let mut worst = (0.0f64, 0.0f64, 0.0f64);
                    for _ in 0..samples_per_thread {
                        let x = draw(function, &mut rng);
                        let got = eval.f64(prog, x);
                        let e = reference(function, x).error_ulps(got);
                        if e > worst.0 {
                            worst = (e, x, got);
                        }
                    }
                    worst
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .fold((0.0, 0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
    });
    eprintln!(
        "{} f64: max {:.4} ulp over {} samples (bound {limit}), worst x = {:e} ({:#018x}) got {:e}",
        function.name(),
        worst.0,
        threads * samples_per_thread,
        worst.1,
        worst.1.to_bits(),
        worst.2
    );
    assert!(
        worst.0 <= limit,
        "{}: {} ulp at {:e}",
        function.name(),
        worst.0,
        worst.1
    );
}

/// Special values: the result must be bit-identical to the host's when the
/// host's is a zero, infinity, one or NaN.
fn specials(function: Function, host: impl Fn(f64) -> f64) {
    let prog = function.expand_f64().expect("an f64 expansion");
    let mut eval = Evaluator::new();
    for x in [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        f64::MAX,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from_bits(0x000f_ffff_ffff_ffff),
        709.78,
        709.79,
        -745.0,
        -745.2,
        -746.0,
        1024.0,
        1023.9,
        -1074.0,
        -1075.0,
        -1076.0,
        1e-300,
        -1e-300,
    ] {
        let want = host(x);
        let got = eval.f64(&prog, x);
        let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
        let exact_class = want == 0.0 || want.is_infinite() || want.is_nan() || want == 1.0;
        if exact_class {
            assert!(same, "{}({x:e}) = {got:e}, host {want:e}", function.name());
        } else {
            let e = reference_or_host(function, x, got);
            assert!(
                e <= 1.0,
                "{}({x:e}) = {got:e}, host {want:e}: {e} ulp",
                function.name()
            );
        }
    }
}

fn reference_or_host(function: Function, x: f64, got: f64) -> f64 {
    if x > 0.0 || matches!(function, Function::Exp | Function::Exp2) {
        reference(function, x).error_ulps(got)
    } else {
        0.0
    }
}

macro_rules! f64_accuracy {
    ($sample:ident, $large:ident, $special:ident, $function:expr, $host:expr) => {
        #[test]
        fn $sample() {
            check($function, 1 << 16);
        }

        #[test]
        #[ignore = "about 2^24 samples: release mode, under a minute"]
        fn $large() {
            check($function, 1 << 20);
        }

        #[test]
        fn $special() {
            specials($function, $host);
        }
    };
}

f64_accuracy!(exp_sample, exp_large, exp_specials, Function::Exp, f64::exp);
f64_accuracy!(
    exp2_sample,
    exp2_large,
    exp2_specials,
    Function::Exp2,
    f64::exp2
);
f64_accuracy!(log_sample, log_large, log_specials, Function::Log, f64::ln);
f64_accuracy!(
    log2_sample,
    log2_large,
    log2_specials,
    Function::Log2,
    f64::log2
);
f64_accuracy!(
    rsqrt_sample,
    rsqrt_large,
    rsqrt_specials,
    Function::Rsqrt,
    |x| 1.0 / x.sqrt()
);
