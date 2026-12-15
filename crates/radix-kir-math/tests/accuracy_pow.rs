//! `pow` against the `f64` `powf` of the host libm, which follows the C99
//! Annex F special cases: a grid of every special value pair, and a dense
//! random sample whose results stay in the finite range.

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

use common::error_ulps;
use radix_kir_math::Function;
use radix_kir_math::bound;
use radix_kir_math::eval::Evaluator;
use radix_kir_math::ir::Ty;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn reference(x: f32, y: f32) -> f64 {
    f64::from(x).powf(f64::from(y))
}

#[test]
fn special_values_match_annex_f() {
    let specials = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        -2.0,
        3.0,
        -3.0,
        0.1,
        1.5,
        1e-45,
        1e-38,
        1e38,
        f32::MAX,
        f32::MIN_POSITIVE,
        16_777_216.0,
        33_554_432.0,
        1e10,
        -1e10,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let prog = Function::Pow.expand_f32();
    let mut eval = Evaluator::new();
    let mut checked = 0;
    for x in specials {
        for y in specials {
            let want = reference(x, y);
            let got = eval.f32x2(&prog, x, y);
            let e = error_ulps(got, want);
            assert!(
                e <= 4.0,
                "pow({x:e}, {y:e}) = {got:e}, want {want:e} ({e} ulp)"
            );
            // A result the host calls exact (zero, one, infinity, NaN) is
            // exact here, including its sign.
            if want == 0.0 || want.is_infinite() || want == 1.0 || want == -1.0 {
                assert_eq!(got.to_bits(), (want as f32).to_bits(), "pow({x:e}, {y:e})");
            }
            checked += 1;
        }
    }
    eprintln!("pow specials: {checked} pairs");
}

#[test]
fn pow_is_within_its_bound_on_a_dense_sample() {
    let prog = Function::Pow.expand_f32();
    let limit = f64::from(bound(Function::Pow, Ty::F32).unwrap().ulps);
    let threads = std::thread::available_parallelism().map_or(4, usize::from) as u64;
    let per_thread = 1u64 << 20;
    let worst = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let prog = &prog;
                scope.spawn(move || {
                    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (t + 1).wrapping_mul(0xdead_beef));
                    let mut eval = Evaluator::new();
                    let mut worst = (0.0f64, 0.0f32, 0.0f32);
                    for _ in 0..per_thread {
                        // x spans 2^-60 .. 2^60 and both signs of an integer y
                        // for a negative base; y keeps y log2 x within +-140.
                        let log2_x = (rng.unit() - 0.5) * 120.0;
                        let x = (2f64.powf(log2_x) * (1.0 + 0.0 * rng.unit())) as f32;
                        let x = if rng.next().trailing_zeros() >= 3 {
                            -x
                        } else {
                            x
                        };
                        let scale = 140.0 / log2_x.abs().max(1e-3);
                        let mut y = ((rng.unit() * 2.0 - 1.0) * scale.min(1e6)) as f32;
                        if x < 0.0 {
                            y = y.round();
                        }
                        let got = eval.f32x2(prog, x, y);
                        let want = reference(x, y);
                        let e = error_ulps(got, want);
                        if e > worst.0 {
                            worst = (e, x, y);
                        }
                    }
                    worst
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .fold(
                (0.0f64, 0.0f32, 0.0f32),
                |a, b| if b.0 > a.0 { b } else { a },
            )
    });
    eprintln!(
        "pow f32: max {:.4} ulp over {} pairs (bound {limit}), worst at x = {:e}, y = {:e}",
        worst.0,
        threads * per_thread,
        worst.1,
        worst.2
    );
    assert!(worst.0 <= limit, "{worst:?}");
}
