//! `atan2` against the `f64` `atan2` of the host libm, which follows the C99
//! Annex F special cases: a grid of every special value pair, and a dense
//! random sample over the finite range, every quadrant and wide ratios.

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

fn reference(y: f32, x: f32) -> f64 {
    f64::from(y).atan2(f64::from(x))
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
        0.4142135,
        -0.4142135,
        1e-45,
        -1e-45,
        1e-38,
        1e38,
        -1e38,
        f32::MAX,
        f32::MIN,
        f32::MIN_POSITIVE,
        16_777_216.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let prog = Function::Atan2.expand_f32();
    let mut eval = Evaluator::new();
    let mut checked = 0;
    for y in specials {
        for x in specials {
            let want = reference(y, x);
            let got = eval.f32x2(&prog, y, x);
            let e = error_ulps(got, want);
            assert!(
                e <= 1.0,
                "atan2({y:e}, {x:e}) = {got:e}, want {want:e} ({e} ulp)"
            );
            // A zero is bit-exact, including its sign.
            if want == 0.0 {
                assert_eq!(
                    got.to_bits(),
                    (want as f32).to_bits(),
                    "atan2({y:e}, {x:e})"
                );
            }
            checked += 1;
        }
    }
    eprintln!("atan2 specials: {checked} pairs");
}

#[test]
fn atan2_is_within_its_bound_on_a_dense_sample() {
    let prog = Function::Atan2.expand_f32();
    let limit = f64::from(bound(Function::Atan2, Ty::F32).unwrap().ulps);
    let threads = std::thread::available_parallelism().map_or(4, usize::from) as u64;
    let per_thread = 1u64 << 17;
    let worst = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let prog = &prog;
                scope.spawn(move || {
                    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (t + 1).wrapping_mul(0xdead_beef));
                    let mut eval = Evaluator::new();
                    let mut worst = (0.0f64, 0.0f32, 0.0f32);
                    for i in 0..per_thread {
                        // Magnitudes over 2^-120 .. 2^120 (so ratios reach 2^240),
                        // every few samples with the two close together.
                        let ey = (rng.unit() - 0.5) * 240.0;
                        let ex = if i % 4 == 0 {
                            ey + (rng.unit() - 0.5) * 2.0
                        } else {
                            (rng.unit() - 0.5) * 240.0
                        };
                        let mut y = 2f64.powf(ey) as f32;
                        let mut x = 2f64.powf(ex) as f32;
                        if rng.next() & 1 == 1 {
                            y = -y;
                        }
                        if rng.next() & 1 == 1 {
                            x = -x;
                        }
                        let got = eval.f32x2(prog, y, x);
                        let want = reference(y, x);
                        let e = error_ulps(got, want);
                        if e > worst.0 {
                            worst = (e, y, x);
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
        "atan2 f32: max {:.4} ulp over {} pairs (bound {limit}), worst at y = {:e}, x = {:e}",
        worst.0,
        threads * per_thread,
        worst.1,
        worst.2
    );
    assert!(worst.0 <= limit, "{worst:?}");
    // The dense sample also checks the stricter rounding accuracy.
    assert!(worst.0 <= 0.51, "{worst:?}");
}
