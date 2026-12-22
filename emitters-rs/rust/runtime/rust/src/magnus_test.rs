// WHY: the float assertions are exact-bit claims (ties, overflow boundary), not tolerances;
// the single-letter names are the arithmetic's own (a, b, q, r, u, v).
#![allow(clippy::float_cmp, clippy::many_single_char_names)]

use super::{Magnus, MagnusError, Radix};
use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

// ---- deterministic generator (SplitMix64; no external crate) -----------------------------

struct Gen(u64);

impl Gen {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn u128(&mut self) -> u128 {
        (u128::from(self.next()) << 64) | u128::from(self.next())
    }

    /// Uniform bit length in `0..=max_bits`, then random bits and a random sign: hits every
    /// limb count and plenty of small and boundary-ish values.
    fn signed(&mut self, max_bits: u32) -> i128 {
        let bits = u32::try_from(self.next() % (u64::from(max_bits) + 1)).unwrap();
        let mask = if bits == 0 {
            0
        } else {
            u128::MAX >> (128 - bits)
        };
        let magnitude = i128::try_from(self.u128() & mask).unwrap();
        if self.next() & 1 == 1 {
            -magnitude
        } else {
            magnitude
        }
    }
}

fn m(x: i128) -> Magnus {
    Magnus::from_i128(x)
}

fn floor_divmod(a: i128, b: i128) -> (i128, i128) {
    let (mut q, mut r) = (a / b, a % b);
    if r != 0 && ((r < 0) != (b < 0)) {
        q -= 1;
        r += b;
    }
    (q, r)
}

fn dec(text: &str) -> Magnus {
    Magnus::parse_decimal(text).unwrap()
}

fn hash_of(x: &Magnus) -> u64 {
    let mut h = DefaultHasher::new();
    x.hash(&mut h);
    h.finish()
}

const ITER: usize = 3000;
const B120: u32 = 120;

// ---- property tests against i128 ---------------------------------------------------------

#[test]
fn prop_add_sub_neg_match_i128() {
    let mut g = Gen(1);
    for _ in 0..ITER {
        let (a, b) = (g.signed(B120), g.signed(B120));
        assert_eq!((&m(a) + &m(b)).to_i128(), Some(a + b), "{a} + {b}");
        assert_eq!((&m(a) - &m(b)).to_i128(), Some(a - b), "{a} - {b}");
        assert_eq!((-m(a)).to_i128(), Some(-a), "-{a}");
        assert_eq!((m(a) + m(b)).to_i128(), Some(a + b), "owned operands");
    }
}

#[test]
fn prop_mul_matches_i128() {
    let mut g = Gen(2);
    for _ in 0..ITER {
        let (a, b) = (g.signed(62), g.signed(62));
        assert_eq!((&m(a) * &m(b)).to_i128(), Some(a * b), "{a} * {b}");
        let (c, d) = (g.signed(B120), g.signed(6));
        assert_eq!((&m(c) * &m(d)).to_i128(), Some(c * d), "{c} * {d}");
    }
}

#[test]
fn prop_mul_large_then_div_recovers_operand() {
    // Products far beyond i128: (a*b)/b == a and (a*b)%b == 0 checks mul and Knuth D together.
    let mut g = Gen(22);
    for _ in 0..500 {
        let big = |g: &mut Gen| {
            (0..6).fold(Magnus::one(), |acc, _| {
                &(&acc * &Magnus::from_u64(g.next() | 1)) + &m(g.signed(40))
            })
        };
        let (a, b) = (big(&mut g), big(&mut g));
        if b.is_zero() {
            continue;
        }
        let product = &a * &b;
        let (q, r) = product.div_mod_floor(&b).unwrap();
        assert_eq!(q, a);
        assert!(r.is_zero());
    }
}

// ---- Karatsuba multiply: randomized equality with the schoolbook oracle -------------------

/// Exactly `count` random limbs, normalized so the high limb is nonzero (or the value is zero).
fn random_limbs_exact(g: &mut Gen, count: usize) -> Vec<u32> {
    let mut limbs: Vec<u32> = (0..count).map(|_| super::lo(g.next())).collect();
    super::trim(&mut limbs);
    limbs
}

/// A random normalized magnitude of 1..=max limbs (zero appears when every limb trims away).
fn random_limbs(g: &mut Gen, max: usize) -> Vec<u32> {
    let count = usize::try_from(g.next() % u64::try_from(max).unwrap()).unwrap() + 1;
    random_limbs_exact(g, count)
}

#[test]
fn karatsuba_equals_schoolbook() {
    let threshold = super::KARATSUBA_THRESHOLD;
    let all_ones = vec![u32::MAX; 2 * threshold + 3];
    let edges: [(Vec<u32>, Vec<u32>); 5] = [
        (Vec::new(), all_ones.clone()),
        (all_ones.clone(), Vec::new()),
        (vec![u32::MAX], all_ones.clone()),
        (all_ones.clone(), vec![u32::MAX]),
        (vec![u32::MAX; threshold], vec![u32::MAX; threshold + 1]),
    ];
    for (a, b) in &edges {
        let got = super::mul_mag(a, b);
        let want = super::mul_mag_schoolbook(a, b);
        assert_eq!(got, want, "edge {a:?} * {b:?}");
    }
    // Fixed-seed sweep: both operands land anywhere in 1..=200 limbs, so the lengths stride
    // the threshold and its multiples, balanced and unequal.
    let mut g = Gen(0xC6A1_0362);
    for round in 0..1200 {
        let a = if round % 4 == 0 {
            vec![u32::MAX; 1 + round % (2 * threshold + 1)]
        } else {
            random_limbs(&mut g, 200)
        };
        let b = if round % 5 == 0 {
            vec![u32::MAX; 1 + round % (2 * threshold + 1)]
        } else {
            random_limbs(&mut g, 200)
        };
        let got = super::mul_mag(&a, &b);
        let want = super::mul_mag_schoolbook(&a, &b);
        assert_eq!(got, want, "round {round}: {a:?} * {b:?}");
    }
    // The exact lengths around the crossover.
    for &(la, lb) in &[
        (threshold - 1, threshold - 1),
        (threshold, threshold),
        (threshold + 1, threshold + 1),
        (threshold, 1),
        (2 * threshold, threshold),
        (2 * threshold + 1, threshold + 1),
        (threshold + 7, 2 * threshold + 9),
        (7 * threshold, 3 * threshold),
    ] {
        let a = random_limbs_exact(&mut g, la);
        let b = random_limbs_exact(&mut g, lb);
        let got = super::mul_mag(&a, &b);
        let want = super::mul_mag_schoolbook(&a, &b);
        assert_eq!(got, want, "{la} x {lb} limbs");
    }
}

// ---- divide-and-conquer division: randomized equality with the Knuth oracle -----------------

/// The pre-divide-and-conquer dispatch: Knuth Algorithm D whenever the dividend reaches the
/// divisor, the trivial zero quotient otherwise. `v.len() >= 2` is required.
fn knuth_oracle(u: &[u32], v: &[u32]) -> (Vec<u32>, Vec<u32>) {
    if super::cmp_mag(u, v) == Ordering::Less {
        (Vec::new(), u.to_vec())
    } else {
        super::divmod_knuth(u, v)
    }
}

/// Exactly `count` limbs with a non-zero top limb (a value-level normalized magnitude).
fn random_fixed_limbs(g: &mut Gen, count: usize, top: u32) -> Vec<u32> {
    let mut v: Vec<u32> = (0..count).map(|_| super::lo(g.next())).collect();
    v[count - 1] = top | 1;
    v
}

#[test]
fn divmod_matches_knuth_oracle() {
    let threshold = super::DIVMOD_THRESHOLD;
    // Edge operands: zero, one, the all-ones limb, powers of BASE, all-ones lengths around the
    // threshold, and a divisor with the longest possible normalization shift (top limb 1).
    let mut edges: Vec<Vec<u32>> = vec![
        Vec::new(),
        vec![1],
        vec![u32::MAX],
        vec![0, 1],
        vec![0, 0, 1],
        vec![0xFFFF_FFFF; threshold - 1],
        vec![0xFFFF_FFFF; threshold],
        vec![0xFFFF_FFFF; threshold + 1],
        vec![0xFFFF_FFFF; 2 * threshold],
        vec![0xFFFF_FFFF; 2 * threshold + 1],
    ];
    let mut lead_one = vec![0_u32; threshold];
    lead_one[threshold - 1] = 1; // BASE^(threshold-1): every limb below the top is zero
    edges.push(lead_one.clone());
    edges.push(super::add_mag(&lead_one, &[1]));
    let mut half_zero = vec![0_u32; 2 * threshold];
    half_zero[2 * threshold - 1] = 0x8000_0000; // low half all zero after the split
    edges.push(half_zero);
    edges.push(vec![u32::MAX; 4 * threshold + 3]);
    for u in &edges {
        for v in &edges {
            if v.len() < 2 {
                continue;
            }
            let got = super::divmod_mag(u, v);
            let want = knuth_oracle(u, v);
            assert_eq!(got, want, "edge {} / {} limbs", u.len(), v.len());
            let (q, r) = got;
            assert_eq!(super::add_mag(&super::mul_mag(&q, v), &r), *u);
            assert_eq!(super::cmp_mag(&r, v), Ordering::Less);
        }
    }
    // Fixed-seed sweep: the divisor strides the threshold (both parities, so the odd-length
    // scaling path runs) and the dividend spans shorter, equal, and up to several blocks.
    let mut g = Gen(0x1F3D_0D35);
    for round in 0..1500 {
        let v_limbs = match round % 8 {
            0 => threshold - 1,
            1 => threshold,
            2 => threshold + 1,
            3 => 2 * threshold - 1,
            4 => 2 * threshold,
            5 => 2 * threshold + 1,
            6 => 3 * threshold + round % 7,
            _ => 5 * threshold + round % (3 * threshold),
        };
        let top = match round % 4 {
            0 => 1,
            1 => 0x8000_0000,
            2 => u32::MAX,
            _ => super::lo(g.next()) | 1,
        };
        let mut v = random_fixed_limbs(&mut g, v_limbs, top);
        if round % 3 == 0 {
            // Zero limbs in the low half make the D3n2n low-half correction nontrivial.
            for limb in v.iter_mut().take(v_limbs / 2).skip(1) {
                *limb = 0;
            }
        }
        let u_limbs = match round % 5 {
            0 => v_limbs.saturating_sub(1 + usize::try_from(g.next() % 3).unwrap()),
            1 => v_limbs,
            2 => v_limbs + 1,
            3 => 2 * v_limbs + usize::try_from(g.next() % 4).unwrap(),
            _ => {
                let spread =
                    usize::try_from(g.next() % u64::try_from(v_limbs + 3).unwrap()).unwrap();
                v_limbs + 1 + spread
            }
        };
        let u_top = super::lo(g.next()) | 1;
        let u = random_fixed_limbs(&mut g, u_limbs, u_top);
        let got = super::divmod_mag(&u, &v);
        let want = knuth_oracle(&u, &v);
        assert_eq!(got, want, "round {round}: {} / {} limbs", u.len(), v.len());
        let (q, r) = got;
        assert_eq!(super::add_mag(&super::mul_mag(&q, &v), &r), u);
        assert_eq!(super::cmp_mag(&r, &v), Ordering::Less);
    }
    // Deep sweep: `u == q*v + r` with `r < v` determines `(q, r)` uniquely, so the identity is
    // a complete oracle without paying Knuth's quadratic cost at sizes that force many
    // recursive halvings (and repeated odd-length scaling) on the divide-and-conquer path.
    for (round, v_limbs) in [
        641_usize, 1023, 1025, 2047, 2049, 3001, 4095, 4097, 5003, 8191, 9999,
    ]
    .into_iter()
    .enumerate()
    {
        let top = match round % 3 {
            0 => 1,
            1 => 0x8000_0000,
            _ => super::lo(g.next()) | 1,
        };
        let mut v = random_fixed_limbs(&mut g, v_limbs, top);
        if round % 2 == 0 {
            for limb in v.iter_mut().take(v_limbs - 1).skip(1).step_by(2) {
                *limb = 0;
            }
        }
        for u_limbs in [v_limbs, 2 * v_limbs + 1, 2 * v_limbs - 1] {
            let u_top = super::lo(g.next()) | 1;
            let u = random_fixed_limbs(&mut g, u_limbs, u_top);
            let (q, r) = super::divmod_mag(&u, &v);
            assert_eq!(
                super::add_mag(&super::mul_mag(&q, &v), &r),
                u,
                "deep {u_limbs} / {v_limbs} limbs"
            );
            assert!(
                super::cmp_mag(&r, &v) == Ordering::Less,
                "deep {u_limbs} / {v_limbs} limbs"
            );
        }
    }
}

// ---- timing oracle (--release), reused by the later inf-conversion units -------------------

#[test]
#[ignore = "timing oracle: run with --release -- --ignored --nocapture"]
fn magnus_scaling() {
    let mut g = Gen(0x5CA1_AB1E);
    for shift in 10..=16 {
        let count = 1_usize << shift;
        let a = random_limbs_exact(&mut g, count);
        let b = random_limbs_exact(&mut g, count);
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let started = std::time::Instant::now();
            let product = super::mul_mag(&a, &b);
            samples.push(started.elapsed());
            std::hint::black_box(&product);
        }
        samples.sort_unstable();
        println!(
            "magnus_scaling mul 2^{shift} limbs: median {:?} min {:?} max {:?}",
            samples[2], samples[0], samples[4]
        );
    }
    // Knuth Algorithm D baseline at the sizes where it is still measurable; the new path is
    // the one under the 3.5 doubling bar, and the baseline is here only as the recorded before.
    for shift in 10..=13 {
        let count = 1_usize << shift;
        let u_top = super::lo(g.next()) | 1;
        let v_top = super::lo(g.next()) | 1;
        let u = random_fixed_limbs(&mut g, 2 * count, u_top);
        let v = random_fixed_limbs(&mut g, count, v_top);
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let started = std::time::Instant::now();
            let result = super::divmod_knuth(&u, &v);
            samples.push(started.elapsed());
            std::hint::black_box(&result);
        }
        samples.sort_unstable();
        println!(
            "magnus_scaling divmod-knuth 2^{shift} limbs: median {:?} min {:?} max {:?}",
            samples[2], samples[0], samples[4]
        );
    }
    for shift in 10..=16 {
        let count = 1_usize << shift;
        let u_top = super::lo(g.next()) | 1;
        let v_top = super::lo(g.next()) | 1;
        let u = random_fixed_limbs(&mut g, 2 * count, u_top);
        let v = random_fixed_limbs(&mut g, count, v_top);
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let started = std::time::Instant::now();
            let result = super::divmod_mag(&u, &v);
            samples.push(started.elapsed());
            std::hint::black_box(&result);
        }
        samples.sort_unstable();
        println!(
            "magnus_scaling divmod 2^{shift} limbs: median {:?} min {:?} max {:?}",
            samples[2], samples[0], samples[4]
        );
    }
    // Text-to-limbs conversion at the sizes the inf width actually sees. The chunked path is
    // O(n^2) and measurable at the two smaller sizes; the recursive split is the new path.
    for shift in 16..=18 {
        let digits = 1_usize << shift;
        let mut text = String::with_capacity(digits);
        text.push(char::from(b'1' + u8::try_from(g.next() % 9).unwrap()));
        for _ in 1..digits {
            text.push(char::from(b'0' + u8::try_from(g.next() % 10).unwrap()));
        }
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let started = std::time::Instant::now();
            let result = Magnus::parse_decimal(&text);
            samples.push(started.elapsed());
            std::hint::black_box(&result);
        }
        samples.sort_unstable();
        println!(
            "magnus_scaling parse-decimal 2^{shift} digits: median {:?} min {:?} max {:?}",
            samples[2], samples[0], samples[4]
        );
    }
    for shift in 16..=17 {
        let digits = 1_usize << shift;
        let mut text = String::with_capacity(digits);
        text.push(char::from(b'1' + u8::try_from(g.next() % 9).unwrap()));
        for _ in 1..digits {
            text.push(char::from(b'0' + u8::try_from(g.next() % 10).unwrap()));
        }
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let started = std::time::Instant::now();
            let result = super::parse_digits_chunked(text.as_bytes(), 10);
            samples.push(started.elapsed());
            std::hint::black_box(&result);
        }
        samples.sort_unstable();
        println!(
            "magnus_scaling parse-decimal-chunked 2^{shift} digits: median {:?} min {:?} max {:?}",
            samples[2], samples[0], samples[4]
        );
    }
    // Limb-to-text conversion at the same digit widths. The nine-digit peel is the quadratic
    // baseline and is measured at the two smaller widths only; the recursive split is the new
    // path.
    for shift in 16..=18 {
        let digits = 1_usize << shift;
        let mut text = String::with_capacity(digits);
        text.push(char::from(b'1' + u8::try_from(g.next() % 9).unwrap()));
        for _ in 1..digits {
            text.push(char::from(b'0' + u8::try_from(g.next() % 10).unwrap()));
        }
        let value = dec(&text);
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let started = std::time::Instant::now();
            let rendered = value.to_string_radix(Radix::Dec);
            samples.push(started.elapsed());
            std::hint::black_box(&rendered);
        }
        samples.sort_unstable();
        println!(
            "magnus_scaling render-decimal 2^{shift} digits: median {:?} min {:?} max {:?}",
            samples[2], samples[0], samples[4]
        );
    }
    for shift in 16..=17 {
        let digits = 1_usize << shift;
        let mut text = String::with_capacity(digits);
        text.push(char::from(b'1' + u8::try_from(g.next() % 9).unwrap()));
        for _ in 1..digits {
            text.push(char::from(b'0' + u8::try_from(g.next() % 10).unwrap()));
        }
        let value = Magnus::parse_decimal(&text).unwrap();
        let mut samples = Vec::with_capacity(5);
        for _ in 0..5 {
            let started = std::time::Instant::now();
            let rendered = super::render_decimal_peel(&value.mag);
            samples.push(started.elapsed());
            std::hint::black_box(&rendered);
        }
        samples.sort_unstable();
        println!(
            "magnus_scaling render-decimal-peel 2^{shift} digits: median {:?} min {:?} max {:?}",
            samples[2], samples[0], samples[4]
        );
    }
}

#[test]
fn prop_div_mod_floor_match_i128() {
    let mut g = Gen(3);
    for _ in 0..ITER {
        let a = g.signed(B120);
        let mut b = g.signed(B120);
        if b == 0 {
            b = 7;
        }
        let (q, r) = floor_divmod(a, b);
        let (mq, mr) = m(a).div_mod_floor(&m(b)).unwrap();
        assert_eq!(mq.to_i128(), Some(q), "{a} / {b}");
        assert_eq!(mr.to_i128(), Some(r), "{a} % {b}");
        assert_eq!(m(a).div_floor(&m(b)).unwrap(), mq);
        assert_eq!(m(a).mod_floor(&m(b)).unwrap(), mr);
        // Floor identity and remainder range hold on the Magnus side too.
        assert_eq!(&(&m(b) * &mq) + &mr, m(a));
        assert!(mr.is_zero() || mr.is_negative() == m(b).is_negative());
    }
}

#[test]
fn prop_bitwise_and_not_match_i128_including_negatives() {
    let mut g = Gen(4);
    for _ in 0..ITER {
        let (a, b) = (g.signed(B120), g.signed(B120));
        assert_eq!(m(a).bit_and(&m(b)).to_i128(), Some(a & b), "{a} & {b}");
        assert_eq!(m(a).bit_or(&m(b)).to_i128(), Some(a | b), "{a} | {b}");
        assert_eq!(m(a).bit_xor(&m(b)).to_i128(), Some(a ^ b), "{a} ^ {b}");
        assert_eq!(m(a).bit_not().to_i128(), Some(!a), "!{a}");
    }
}

#[test]
fn prop_shifts_match_i128() {
    let mut g = Gen(5);
    for _ in 0..ITER {
        let a = g.signed(B120);
        let n = g.next() % 140;
        let right = if n >= 127 {
            if a < 0 { -1 } else { 0 }
        } else {
            a >> n
        };
        assert_eq!(m(a).shr(n).to_i128(), Some(right), "{a} >> {n}");
        let small = g.signed(60);
        let k = g.next() % 60;
        assert_eq!(
            m(small).shl(k).unwrap().to_i128(),
            Some(small << k),
            "{small} << {k}"
        );
    }
}

#[test]
fn prop_potentia_matches_i128() {
    let mut g = Gen(6);
    for _ in 0..ITER {
        let base = g.signed(14);
        let exp = g.next() % 10;
        let want = base.checked_pow(u32::try_from(exp).unwrap());
        let got = m(base).potentia(&Magnus::from_u64(exp)).unwrap();
        match want {
            Some(v) => assert_eq!(got.to_i128(), Some(v), "{base}^{exp}"),
            None => assert!(got.to_i128().is_none(), "{base}^{exp} overflows i128"),
        }
    }
}

#[test]
fn prop_cmp_eq_hash_ord_consistent_with_i128() {
    let mut g = Gen(7);
    let mut values: Vec<i128> = (0..400).map(|_| g.signed(B120)).collect();
    for &a in values.iter().take(150) {
        let b = g.signed(B120);
        assert_eq!(m(a).cmp(&m(b)), a.cmp(&b), "{a} vs {b}");
        assert_eq!(m(a) == m(b), a == b);
        assert_eq!(m(a).partial_cmp(&m(b)), Some(a.cmp(&b)));
        // The same value reached by a different route is equal and hashes equal.
        let rebuilt = &(&m(a) + &m(b)) - &m(b);
        assert_eq!(rebuilt, m(a));
        assert_eq!(hash_of(&rebuilt), hash_of(&m(a)));
    }
    let mut magnus: Vec<Magnus> = values.iter().map(|&v| m(v)).collect();
    values.sort_unstable();
    magnus.sort();
    let sorted: Vec<Option<i128>> = magnus.iter().map(Magnus::to_i128).collect();
    assert_eq!(sorted, values.iter().map(|&v| Some(v)).collect::<Vec<_>>());
}

#[test]
fn zero_is_canonical_and_never_negative() {
    let zero = Magnus::zero();
    let negated = -Magnus::zero();
    let cancelled = &m(5) - &m(5);
    let shifted = m(-1).shr(10).abs() - Magnus::one();
    for z in [&negated, &cancelled, &shifted] {
        assert_eq!(*z, zero);
        assert_eq!(hash_of(z), hash_of(&zero));
        assert!(!z.is_negative());
        assert_eq!(z.signum(), 0);
        assert_eq!(z.bit_len(), 0);
    }
    assert_eq!(dec("-0"), zero);
    assert_eq!(m(-3).signum(), -1);
    assert_eq!(m(3).signum(), 1);
    assert!(Magnus::zero().is_zero() && !m(1).is_zero());
    assert!(m(-3).is_odd() && !m(-4).is_odd());
}

// ---- known vectors ------------------------------------------------------------------------

#[test]
fn two_to_the_200_and_fifty_factorial() {
    let two_200 = Magnus::from(2_u64)
        .potentia(&Magnus::from(200_u64))
        .unwrap();
    assert_eq!(
        two_200.to_string(),
        "1606938044258990275541962092341162602522202993782792835301376"
    );
    assert_eq!(Magnus::one().shl(200).unwrap(), two_200);
    assert_eq!(two_200.bit_len(), 201);

    let fact = (1..=50_u64).fold(Magnus::one(), |acc, k| &acc * &Magnus::from_u64(k));
    assert_eq!(
        fact.to_string(),
        "30414093201713378043612608166064768844377641568960512000000000000"
    );
    // 50! / 49! == 50 and 50! % 49! == 0.
    let fact49 = (1..=49_u64).fold(Magnus::one(), |acc, k| &acc * &Magnus::from_u64(k));
    assert_eq!(fact.div_floor(&fact49).unwrap(), m(50));
    assert!(fact.mod_floor(&fact49).unwrap().is_zero());
    assert_eq!(
        Magnus::from(3_u64)
            .potentia(&Magnus::from(100_u64))
            .unwrap()
            .to_string(),
        "515377520732011331036461129765621272702107522001"
    );
}

#[test]
fn ten_pow_40_over_ten_pow_20() {
    let ten = Magnus::from(10_u64);
    let p40 = ten.potentia(&Magnus::from(40_u64)).unwrap();
    let p20 = ten.potentia(&Magnus::from(20_u64)).unwrap();
    assert_eq!(p40.to_string(), format!("1{}", "0".repeat(40)));
    let (q, r) = p40.div_mod_floor(&p20).unwrap();
    assert_eq!(q, p20);
    assert!(r.is_zero());
    // One more than the dividend leaves remainder 1; negative dividend floors away from zero.
    let (q1, r1) = (&p40 + &Magnus::one()).div_mod_floor(&p20).unwrap();
    assert_eq!((q1, r1), (p20.clone(), Magnus::one()));
    let (qn, rn) = (-(&p40 + &Magnus::one())).div_mod_floor(&p20).unwrap();
    assert_eq!(qn, -(&p20 + &Magnus::one()));
    assert_eq!(rn, &p20 - &Magnus::one());
}

fn limbs_to_magnus(limbs: &[u32]) -> Magnus {
    Magnus::from_parts(false, limbs.to_vec())
}

/// Independent slow reference: binary long division on magnitudes.
fn slow_divmod(u: &Magnus, v: &Magnus) -> (Magnus, Magnus) {
    let mut q = Magnus::zero();
    let mut r = Magnus::zero();
    for bit in (0..u.bit_len()).rev() {
        r = r.shl(1).unwrap();
        if super::get_bit(&u.mag, usize::try_from(bit).unwrap()) {
            r = &r + &Magnus::one();
        }
        q = q.shl(1).unwrap();
        if r >= *v {
            r = &r - v;
            q = &q + &Magnus::one();
        }
    }
    (q, r)
}

#[test]
fn knuth_d_add_back_vector() {
    // The Hacker's Delight vector that forces step D6 (qhat one too large, add back):
    // u = 0x8000_0000_0000_0000_0000_0003, v = 0x2000_0000_0000_0001.
    // The true quotient is 3; qhat overshoots to 4 before the add-back repairs it.
    let u = limbs_to_magnus(&[3, 0, 0x8000_0000]);
    let v = limbs_to_magnus(&[1, 0, 0x2000_0000]);
    let (q, r) = u.div_mod_floor(&v).unwrap();
    assert_eq!(q, m(3));
    assert_eq!(r, limbs_to_magnus(&[0, 0, 0x2000_0000]));
    assert_eq!(&(&v * &q) + &r, u);
}

#[test]
fn knuth_d_qhat_correction_vectors() {
    // qhat correction (step D3), third-limb test: the two-limb estimate is 2 but the true
    // quotient digit is 1 (u = 2^64, v = 0x8000_0000_0000_0001).
    let u = limbs_to_magnus(&[0, 0, 1]);
    let v = limbs_to_magnus(&[1, 0x8000_0000]);
    assert_eq!(u.div_mod_floor(&v).unwrap(), (m(1), &u - &v));
    // qhat == BASE branch: the window's top limb equals the divisor's top limb, so the first
    // estimate is 2^32 and must be clamped before the multiply.
    let u = limbs_to_magnus(&[0, 0, 0x8000_0000]);
    let v = limbs_to_magnus(&[0xFFFF_FFFF, 0x8000_0000]);
    let (q, r) = u.div_mod_floor(&v).unwrap();
    assert_eq!(&(&v * &q) + &r, u);
    assert!(r < v);
    assert_eq!((q, r), slow_divmod(&u, &v));

    // All-ones dividend by all-ones-ish divisors (the classic worst cases for qhat).
    let u = limbs_to_magnus(&[0xFFFF_FFFF; 6]);
    for v in [
        limbs_to_magnus(&[0xFFFF_FFFF, 0xFFFF_FFFF]),
        limbs_to_magnus(&[0, 0x8000_0000]),
        limbs_to_magnus(&[0xFFFF_FFFF, 0x8000_0000, 0xFFFF_FFFF]),
    ] {
        let (q, r) = u.div_mod_floor(&v).unwrap();
        assert_eq!((q, r), slow_divmod(&u, &v));
    }
}

#[test]
fn knuth_d_structured_sweep_against_slow_reference() {
    // Every combination of edge limbs: dividends of 3 limbs (and 4 over a narrower set),
    // divisors of 2 and 3 limbs with a non-zero top limb.
    let edge = [0_u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF];
    let mut checked = 0_usize;
    for u0 in edge {
        for u1 in edge {
            for u2 in edge {
                let u = limbs_to_magnus(&[u0, u1, u2]);
                for v0 in edge {
                    for v1 in edge {
                        if v1 == 0 {
                            continue;
                        }
                        let v = limbs_to_magnus(&[v0, v1]);
                        let (q, r) = u.div_mod_floor(&v).unwrap();
                        assert_eq!((q, r), slow_divmod(&u, &v), "{u:?} / {v:?}");
                        checked += 1;
                        for v2 in edge {
                            if v2 == 0 {
                                continue;
                            }
                            let w = limbs_to_magnus(&[v0, v1, v2]);
                            assert_eq!(u.div_mod_floor(&w).unwrap(), slow_divmod(&u, &w));
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 2000, "sweep ran {checked} divisions");
}

#[test]
fn knuth_d_random_wide_operands_against_slow_reference() {
    let mut g = Gen(8);
    for _ in 0..200 {
        let limbs = |g: &mut Gen, n: usize| {
            let mut v: Vec<u32> = (0..n)
                .map(|_| u32::try_from(g.next() & 0xFFFF_FFFF).unwrap())
                .collect();
            // Bias toward the boundary limbs Algorithm D is sensitive to.
            if g.next().is_multiple_of(3) {
                v[0] = 0xFFFF_FFFF;
            }
            limbs_to_magnus(&v)
        };
        let (un, vn) = (2 + g.next() % 6, 2 + g.next() % 3);
        let u = limbs(&mut g, usize::try_from(un).unwrap());
        let v = limbs(&mut g, usize::try_from(vn).unwrap());
        if v.is_zero() {
            continue;
        }
        assert_eq!(u.div_mod_floor(&v).unwrap(), slow_divmod(&u, &v));
    }
}

#[test]
fn floor_div_mod_sign_matrix() {
    // (a, b, floor quotient, floor remainder)
    let table: [(i128, i128, i128, i128); 12] = [
        (7, 2, 3, 1),
        (-7, 2, -4, 1),
        (7, -2, -4, -1),
        (-7, -2, 3, -1),
        (8, 2, 4, 0),
        (-8, 2, -4, 0),
        (8, -2, -4, 0),
        (-8, -2, 4, 0),
        (0, 5, 0, 0),
        (0, -5, 0, 0),
        (1, 5, 0, 1),
        (-1, 5, -1, 4),
    ];
    for (a, b, q, r) in table {
        let (mq, mr) = m(a).div_mod_floor(&m(b)).unwrap();
        assert_eq!(
            (mq.to_i128(), mr.to_i128()),
            (Some(q), Some(r)),
            "{a} div {b}"
        );
    }
    // The same matrix on multi-limb values (scale everything by 2^100 and 3).
    let big = Magnus::one().shl(100).unwrap();
    let three = m(3);
    for (a, b) in [(7, 2), (-7, 2), (7, -2), (-7, -2), (-1, 5)] {
        let ma = &(&m(a) * &big) + &three;
        let mb = &m(b) * &big;
        let (q, r) = ma.div_mod_floor(&mb).unwrap();
        assert_eq!(&(&mb * &q) + &r, ma);
        assert!(r.is_zero() || r.is_negative() == mb.is_negative());
        assert!(r.abs() < mb.abs());
    }
    assert_eq!(
        m(5).div_floor(&Magnus::zero()),
        Err(MagnusError::DivisionByZero)
    );
    assert_eq!(
        m(5).mod_floor(&Magnus::zero()),
        Err(MagnusError::DivisionByZero)
    );
    assert_eq!(
        Magnus::zero().div_mod_floor(&Magnus::zero()),
        Err(MagnusError::DivisionByZero)
    );
}

// ---- potentia, shifts, ceilings -----------------------------------------------------------

#[test]
fn potentia_edge_cases() {
    let pow = |b: i128, e: i128| m(b).potentia(&m(e));
    assert_eq!(pow(0, 0), Ok(Magnus::one()), "0^0 == 1");
    assert_eq!(pow(2, 0), Ok(Magnus::one()));
    assert_eq!(pow(-7, 0), Ok(Magnus::one()));
    assert_eq!(pow(0, 5), Ok(Magnus::zero()));
    assert_eq!(pow(1, 1_000_000), Ok(Magnus::one()));
    assert_eq!(pow(-2, 3), Ok(m(-8)));
    assert_eq!(pow(-2, 4), Ok(m(16)));
    // A negative exponent is the ruling-28 error, for every base including 0 and 1.
    for base in [-3, -1, 0, 1, 2] {
        assert_eq!(
            pow(base, -1),
            Err(MagnusError::NegativeExponent),
            "{base}^-1"
        );
    }
    // Exponents beyond u64: only 0, 1, -1 are representable.
    let huge_even = Magnus::one().shl(70).unwrap();
    let huge_odd = &huge_even + &Magnus::one();
    assert_eq!(m(1).potentia(&huge_odd), Ok(Magnus::one()));
    assert_eq!(m(-1).potentia(&huge_even), Ok(Magnus::one()));
    assert_eq!(m(-1).potentia(&huge_odd), Ok(m(-1)));
    assert_eq!(m(0).potentia(&huge_odd), Ok(Magnus::zero()));
    assert_eq!(m(2).potentia(&huge_odd), Err(MagnusError::Unrepresentable));
    // Just-beyond-u64 exponent boundary handled, u64::MAX itself with base 1 is fine.
    assert_eq!(m(-1).potentia(&Magnus::from_u64(u64::MAX)), Ok(m(-1)));
}

#[test]
fn shifts_by_limb_width_and_large_counts() {
    let one = Magnus::one();
    for n in [0_u64, 1, 31, 32, 33, 63, 64, 65, 95, 96, 97, 1000, 4096] {
        let up = one.shl(n).unwrap();
        assert_eq!(up.bit_len(), n + 1, "1 << {n}");
        assert_eq!(up.shr(n), one, "(1 << {n}) >> {n}");
        assert_eq!(up.shr(n + 1), Magnus::zero());
        let down = (-one.clone()).shl(n).unwrap();
        assert_eq!(down.shr(n), m(-1));
    }
    // Shift right of negatives floors: -1 stays -1 forever, -5 >> 1 == -3, -4 >> 2 == -1.
    assert_eq!(m(-1).shr(1), m(-1));
    assert_eq!(m(-1).shr(u64::MAX), m(-1));
    assert_eq!(m(-5).shr(1), m(-3));
    assert_eq!(m(-4).shr(2), m(-1));
    assert_eq!(m(-4).shr(3), m(-1));
    assert_eq!(m(5).shr(u64::MAX), Magnus::zero());
    // Multi-limb negative floor shift agrees with floor division by 2^n.
    let x = &(&Magnus::one().shl(200).unwrap() * &m(-3)) - &m(1);
    for n in [1_u64, 31, 32, 33, 64, 199, 201, 250] {
        let pow = Magnus::one().shl(n).unwrap();
        assert_eq!(x.shr(n), x.div_floor(&pow).unwrap(), "x >> {n}");
    }
    // shl of zero is zero for any count; an unaddressable shift of a non-zero value errs.
    assert_eq!(Magnus::zero().shl(u64::MAX), Ok(Magnus::zero()));
    assert_eq!(m(1).shl(u64::MAX), Err(MagnusError::Unrepresentable));
    // Magnus-valued counts.
    assert_eq!(m(1).shl_by(&m(-1)), Err(MagnusError::NegativeShift));
    assert_eq!(m(1).shr_by(&m(-1)), Err(MagnusError::NegativeShift));
    assert_eq!(m(1).shl_by(&m(10)), Ok(m(1024)));
    assert_eq!(m(-1024).shr_by(&m(10)), Ok(m(-1)));
    assert_eq!(
        m(1024).shr_by(&Magnus::one().shl(80).unwrap()),
        Ok(Magnus::zero())
    );
    assert_eq!(
        Magnus::zero().shl_by(&Magnus::one().shl(80).unwrap()),
        Ok(Magnus::zero())
    );
    assert_eq!(
        m(1).shl_by(&Magnus::one().shl(80).unwrap()),
        Err(MagnusError::Unrepresentable)
    );
}

#[test]
fn ceiling_hooks_fail_fast() {
    assert!(m(2).potentia_within(&m(1000), 1001).is_ok());
    assert_eq!(
        m(2).potentia_within(&m(1000), 1000),
        Err(MagnusError::CeilingExceeded)
    );
    // Fails before computing: 3^(2^60) is never attempted.
    assert_eq!(
        m(3).potentia_within(&Magnus::from_u64(1 << 60), 1 << 31),
        Err(MagnusError::CeilingExceeded)
    );
    // Small bases are free regardless of the ceiling.
    assert_eq!(
        m(1).potentia_within(&Magnus::from_u64(1 << 60), 1),
        Ok(Magnus::one())
    );
    assert!(m(1).shl_within(99, 100).is_ok());
    assert_eq!(m(1).shl_within(100, 100), Err(MagnusError::CeilingExceeded));
    assert_eq!(Magnus::zero().shl_within(1 << 40, 1), Ok(Magnus::zero()));
    let big = Magnus::one().shl(99).unwrap();
    assert!(big.mul_within(&m(2), 101).is_ok());
    assert_eq!(
        big.mul_within(&m(4), 101),
        Err(MagnusError::CeilingExceeded)
    );
    assert!(big.exceeds_ceiling(99) && !big.exceeds_ceiling(100));
}

// ---- conversions --------------------------------------------------------------------------

#[test]
fn checked_narrowing_boundaries() {
    let cases: [(i128, Option<i64>, Option<u64>); 8] = [
        (0, Some(0), Some(0)),
        (-1, Some(-1), None),
        (
            i128::from(i64::MAX),
            Some(i64::MAX),
            Some(i64::MAX.unsigned_abs()),
        ),
        (i128::from(i64::MAX) + 1, None, Some(1 << 63)),
        (i128::from(i64::MIN), Some(i64::MIN), None),
        (i128::from(i64::MIN) - 1, None, None),
        (i128::from(u64::MAX), None, Some(u64::MAX)),
        (i128::from(u64::MAX) + 1, None, None),
    ];
    for (x, i, u) in cases {
        assert_eq!(m(x).to_i64(), i, "to_i64({x})");
        assert_eq!(m(x).to_u64(), u, "to_u64({x})");
    }
    assert_eq!(m(i128::MAX).to_i128(), Some(i128::MAX));
    assert_eq!(m(i128::MIN).to_i128(), Some(i128::MIN));
    assert_eq!((&m(i128::MAX) + &m(1)).to_i128(), None);
    assert_eq!((&m(i128::MIN) - &m(1)).to_i128(), None);
    assert_eq!(Magnus::from_u128(u128::MAX).to_u128(), Some(u128::MAX));
    assert_eq!((&Magnus::from_u128(u128::MAX) + &m(1)).to_u128(), None);
    assert_eq!(m(-1).to_u128(), None);
    assert_eq!(Magnus::from_u128(u128::MAX).to_i128(), None);
    assert_eq!(Magnus::from(i64::MIN).to_i64(), Some(i64::MIN));
    assert_eq!(Magnus::from(u64::MAX).to_u64(), Some(u64::MAX));
    assert_eq!(Magnus::from(-5_i32).to_i64(), Some(-5));
    assert_eq!(Magnus::from(5_u32).to_u64(), Some(5));
}

#[test]
fn low_u128_wrapping_is_twos_complement_mod_2_128() {
    let mut g = Gen(9);
    for _ in 0..ITER {
        let a = g.signed(B120);
        assert_eq!(m(a).low_u128_wrapping(), a.cast_unsigned(), "{a}");
    }
    let two_130 = Magnus::one().shl(130).unwrap();
    assert_eq!((&two_130 + &m(5)).low_u128_wrapping(), 5);
    assert_eq!((&m(7) - &two_130).low_u128_wrapping(), 7);
    assert_eq!(m(-1).low_u128_wrapping(), u128::MAX);
}

#[test]
fn to_f64_matches_i128_cast_nearest_even() {
    let mut g = Gen(10);
    for _ in 0..ITER {
        let a = g.signed(B120);
        // `i128 as f64` rounds to nearest, ties to even: the oracle.
        #[allow(clippy::cast_precision_loss)]
        let want = a as f64;
        assert_eq!(m(a).to_f64().to_bits(), want.to_bits(), "{a}");
    }
}

#[test]
fn to_f64_rounding_ties_and_sticky_bits() {
    let p = |e: u64| Magnus::one().shl(e).unwrap();
    // 2^53 + 1 is a tie between 2^53 (even mantissa) and 2^53 + 2: down. 2^53 + 3 ties up.
    assert_eq!((&p(53) + &m(1)).to_f64(), 9_007_199_254_740_992.0);
    assert_eq!((&p(53) + &m(3)).to_f64(), 9_007_199_254_740_996.0);
    // Beyond 64 bits the tie lives below the dropped limbs: the sticky bit decides.
    // ulp(2^100) == 2^48; half ulp == 2^47.
    let base = p(100);
    let half = p(47);
    assert_eq!(
        (&base + &half).to_f64(),
        2.0_f64.powi(100),
        "exact tie rounds to even"
    );
    assert_eq!(
        (&(&base + &half) + &m(1)).to_f64(),
        2.0_f64.powi(100) + 2.0_f64.powi(48),
        "tie plus a sticky bit far below rounds up"
    );
    assert_eq!(
        (&base + &p(46)).to_f64(),
        2.0_f64.powi(100),
        "below the tie rounds down"
    );
    // The odd neighbour: 2^100 + 2^48 has an odd mantissa, so its tie rounds up to even.
    let odd = &base + &p(48);
    assert_eq!(
        (&odd + &half).to_f64(),
        2.0_f64.powi(100) + 2.0 * 2.0_f64.powi(48)
    );
    // Negatives mirror.
    assert_eq!((-(&base + &half)).to_f64(), -(2.0_f64.powi(100)));
    // Sticky bit only in the lowest limb of a ~300-bit value.
    let wide = &(&p(300) + &p(247)) + &m(1);
    assert_eq!(wide.to_f64(), 2.0_f64.powi(300) + 2.0_f64.powi(248));
    assert_eq!(Magnus::zero().to_f64().to_bits(), 0.0_f64.to_bits());
}

#[test]
fn to_f64_overflow_boundary_at_two_to_the_1024() {
    let p = |e: u64| Magnus::one().shl(e).unwrap();
    assert_eq!(p(1023).to_f64(), 2.0_f64.powi(1023));
    assert_eq!(p(1023).bit_len(), 1024);
    let max = &p(1024) - &p(971); // f64::MAX == 2^1024 - 2^971
    assert_eq!(max.to_f64(), f64::MAX);
    // Exactly half an ulp above f64::MAX is a tie that rounds to even, i.e. up to 2^1024.
    let tie = &p(1024) - &p(970);
    assert_eq!(tie.to_f64(), f64::INFINITY);
    assert_eq!(
        (&tie - &m(1)).to_f64(),
        f64::MAX,
        "one below the tie stays finite"
    );
    assert_eq!((&p(1024) - &m(1)).to_f64(), f64::INFINITY);
    assert_eq!(p(1024).to_f64(), f64::INFINITY);
    assert_eq!((-p(1024)).to_f64(), f64::NEG_INFINITY);
    assert_eq!((-tie).to_f64(), f64::NEG_INFINITY);
    assert_eq!(p(5000).to_f64(), f64::INFINITY);
    assert_eq!(Magnus::from_f64(f64::MAX).unwrap().to_f64(), f64::MAX);
    assert_eq!(Magnus::from_f64(f64::MIN).unwrap().to_f64(), f64::MIN);
}

#[test]
fn from_f64_truncates_toward_zero_and_rejects_non_finite() {
    let f = |x: f64| Magnus::from_f64(x).unwrap();
    assert_eq!(f(2.9), m(2));
    assert_eq!(
        f(-2.9),
        m(-2),
        "negative truncation is toward zero, not floor"
    );
    assert_eq!(f(-0.5), Magnus::zero());
    assert!(!f(-0.5).is_negative());
    assert_eq!(f(-0.0), Magnus::zero());
    assert_eq!(f(0.999_999_999_999_999_9), Magnus::zero());
    assert_eq!(f(-1.0), m(-1));
    assert_eq!(
        f(f64::MIN_POSITIVE / 2.0),
        Magnus::zero(),
        "subnormals truncate to 0"
    );
    assert_eq!(f(9_007_199_254_740_993.0), m(9_007_199_254_740_992));
    assert_eq!(f(1e30).to_string(), "1000000000000000019884624838656");
    assert_eq!(f(-1e30).to_string(), "-1000000000000000019884624838656");
    assert_eq!(
        f(18_446_744_073_709_551_616.0),
        Magnus::one().shl(64).unwrap()
    );
    assert_eq!(
        f(f64::MAX),
        &Magnus::one().shl(1024).unwrap() - &Magnus::one().shl(971).unwrap()
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(Magnus::from_f64(bad), Err(MagnusError::NotFinite));
    }
    let mut g = Gen(11);
    for _ in 0..ITER {
        let raw = g.u128();
        #[allow(clippy::cast_precision_loss)]
        let x = (raw >> 8) as f64 * if g.next() & 1 == 1 { -1.0 } else { 1.0 } / 4.0;
        #[allow(clippy::cast_possible_truncation)]
        let want = x as i128; // saturating, truncating toward zero
        assert_eq!(f(x).to_i128(), Some(want), "{x}");
    }
}

#[test]
fn bytes_are_minimal_twos_complement() {
    let cases: [(i128, &[u8]); 13] = [
        (0, &[0x00]),
        (1, &[0x01]),
        (127, &[0x7F]),
        (128, &[0x00, 0x80]),
        (255, &[0x00, 0xFF]),
        (256, &[0x01, 0x00]),
        (-1, &[0xFF]),
        (-127, &[0x81]),
        (-128, &[0x80]),
        (-129, &[0xFF, 0x7F]),
        (-256, &[0xFF, 0x00]),
        (32767, &[0x7F, 0xFF]),
        (-32768, &[0x80, 0x00]),
    ];
    for (x, be) in cases {
        assert_eq!(m(x).to_bytes_be(), be, "be {x}");
        let mut le = be.to_vec();
        le.reverse();
        assert_eq!(m(x).to_bytes_le(), le, "le {x}");
        assert_eq!(Magnus::from_bytes_be(be), m(x), "decode be {x}");
        assert_eq!(Magnus::from_bytes_le(&le), m(x), "decode le {x}");
    }
    // Decode accepts any length: redundant sign bytes do not change the value.
    assert_eq!(Magnus::from_bytes_be(&[]), Magnus::zero());
    assert_eq!(Magnus::from_bytes_be(&[0, 0, 0, 5]), m(5));
    assert_eq!(Magnus::from_bytes_be(&[0xFF, 0xFF, 0xFF]), m(-1));
    assert_eq!(
        Magnus::from_bytes_le(&[0xFF, 0xFF, 0xFF, 0xFF, 0xFF]),
        m(-1)
    );
    assert_eq!(Magnus::from_bytes_be(&[0xFF, 0x80]), m(-128));
    let mut g = Gen(12);
    for _ in 0..ITER {
        let big = &(&m(g.signed(B120)) * &m(g.signed(B120))) * &m(g.signed(B120));
        assert_eq!(Magnus::from_bytes_be(&big.to_bytes_be()), big);
        assert_eq!(Magnus::from_bytes_le(&big.to_bytes_le()), big);
        // Minimality: dropping the top byte changes the value.
        let bytes = big.to_bytes_be();
        if bytes.len() > 1 {
            assert_ne!(Magnus::from_bytes_be(&bytes[1..]), big);
        }
    }
}

// ---- text ---------------------------------------------------------------------------------

#[test]
fn decimal_parse_and_render_match_i128() {
    let mut g = Gen(13);
    for _ in 0..ITER {
        let a = g.signed(B120);
        assert_eq!(m(a).to_string(), a.to_string());
        assert_eq!(dec(&a.to_string()).to_i128(), Some(a));
        assert_eq!(a.to_string().parse::<Magnus>().unwrap().to_i128(), Some(a));
    }
    assert_eq!(dec("+5"), m(5));
    assert_eq!(dec("-0"), Magnus::zero());
    assert_eq!(dec("0000"), Magnus::zero());
    assert_eq!(dec("00012"), m(12));
    assert_eq!(format!("{:>6}", m(-42)), "   -42");
    assert_eq!(format!("{:06}", m(42)), "000042");
    assert_eq!(format!("{:?}", m(-42)), "Magnus(-42)");
}

#[test]
fn radix_render_matches_i128_and_round_trips() {
    let mut g = Gen(14);
    for _ in 0..ITER {
        let a = g.signed(B120);
        let mag = a.unsigned_abs();
        let sign = if a < 0 { "-" } else { "" };
        assert_eq!(m(a).to_string_radix(Radix::Hex), format!("{sign}{mag:x}"));
        assert_eq!(m(a).to_string_radix(Radix::Bin), format!("{sign}{mag:b}"));
        assert_eq!(m(a).to_string_radix(Radix::Oct), format!("{sign}{mag:o}"));
        assert_eq!(m(a).to_string_radix(Radix::Dec), a.to_string());
    }
    // Wide round trips in every radix, beyond i128.
    for _ in 0..300 {
        let wide = &(&m(g.signed(B120)) * &m(g.signed(B120))) * &m(g.signed(B120));
        for radix in [Radix::Bin, Radix::Oct, Radix::Dec, Radix::Hex] {
            let text = wide.to_string_radix(radix);
            assert_eq!(
                Magnus::parse_radix(&text, radix),
                Ok(wide.clone()),
                "{radix:?} {text}"
            );
        }
    }
    assert_eq!(m(255).to_string_radix(Radix::Hex), "ff");
    assert_eq!(m(255).to_string_radix(Radix::Bin), "11111111");
    assert_eq!(m(255).to_string_radix(Radix::Oct), "377");
    assert_eq!(Magnus::zero().to_string_radix(Radix::Hex), "0");
    assert_eq!(Magnus::zero().to_string_radix(Radix::Bin), "0");
    assert_eq!(Magnus::parse_radix("FF", Radix::Hex), Ok(m(255)));
    assert_eq!(Magnus::parse_radix("-fF", Radix::Hex), Ok(m(-255)));
    assert_eq!(Magnus::parse_radix("+101", Radix::Bin), Ok(m(5)));
    assert_eq!(Magnus::parse_radix("0777", Radix::Oct), Ok(m(511)));
    // 2^200 in hex is a 1 followed by 50 zeros.
    assert_eq!(
        Magnus::one().shl(200).unwrap().to_string_radix(Radix::Hex),
        format!("1{}", "0".repeat(50))
    );
}

#[test]
fn decimal_parse_matches_chunked_oracle() {
    fn oracle(text: &str) -> Result<Magnus, MagnusError> {
        let (neg, digits) = match text.as_bytes().first() {
            Some(b'-') => (true, &text[1..]),
            Some(b'+') => (false, &text[1..]),
            _ => (false, text),
        };
        if digits.is_empty() {
            return Err(MagnusError::Malformed);
        }
        super::parse_digits_chunked(digits.as_bytes(), 10).map(|mag| Magnus::from_parts(neg, mag))
    }

    let t = super::DECIMAL_PARSE_DC_THRESHOLD;
    let mut g = Gen(0xDEC1_0A11);

    // Long random strings: the divide-and-conquer path must equal the chunked oracle, and the
    // sign distribution covers negative, positive and unsigned input.
    for _ in 0..200 {
        let len = 1 + usize::try_from(g.next() % 5000).unwrap();
        let mut text = String::with_capacity(len + 1);
        match g.next() % 6 {
            0 | 1 => text.push('-'),
            2 => text.push('+'),
            _ => {}
        }
        for _ in 0..len {
            text.push(char::from(b'0' + u8::try_from(g.next() % 10).unwrap()));
        }
        assert_eq!(Magnus::parse_decimal(&text), oracle(&text), "len {len}");
    }

    // Lengths straddling the switch threshold and the split-power boundaries.
    for len in [
        t - 1,
        t,
        t + 1,
        2 * t,
        2 * t + 1,
        (9 << 7) - 1,
        9 << 7,
        (9 << 7) + 1,
    ] {
        let mut random = String::with_capacity(len);
        for _ in 0..len {
            random.push(char::from(b'0' + u8::try_from(g.next() % 10).unwrap()));
        }
        for text in [random, "9".repeat(len), format!("1{}", "0".repeat(len - 1))] {
            assert_eq!(Magnus::parse_decimal(&text), oracle(&text), "len {len}");
        }
    }

    // Leading zeros do not change the value; an all-zero magnitude is exactly zero.
    let zeros = "0".repeat(t + 50);
    let padded = format!("{zeros}7");
    assert_eq!(Magnus::parse_decimal(&padded), oracle(&padded));
    assert_eq!(Magnus::parse_decimal(&zeros), oracle(&zeros));
    assert!(Magnus::parse_decimal(&zeros).unwrap().is_zero());

    // Small cases, including a sign on a zero magnitude.
    for text in ["5", "0", "-0"] {
        assert_eq!(Magnus::parse_decimal(text), oracle(text));
    }

    // Malformed text fails identically to the oracle: empty and bare signs.
    for text in ["", "-", "+"] {
        assert_eq!(Magnus::parse_decimal(text), oracle(text));
    }
    // A non-digit at the start, middle and end, and a sign in the middle.
    let len = t + 100;
    let digits = "7".repeat(len);
    for pos in [0, len / 2, len - 1] {
        let mut bad = digits.clone();
        bad.replace_range(pos..=pos, "x");
        assert_eq!(oracle(&bad), Err(MagnusError::Malformed));
        assert_eq!(Magnus::parse_decimal(&bad), oracle(&bad));
    }
    let mut bad = digits;
    let mid = len / 2;
    bad.replace_range(mid..=mid, "-");
    assert_eq!(oracle(&bad), Err(MagnusError::Malformed));
    assert_eq!(Magnus::parse_decimal(&bad), oracle(&bad));
}

#[test]
fn decimal_render_matches_peel_oracle() {
    /// The pre-split decimal render, with the sign the caller would prepend.
    fn peel_oracle(x: &Magnus) -> String {
        let text = super::render_decimal_peel(&x.mag);
        if x.neg { format!("-{text}") } else { text }
    }

    let t = super::DECIMAL_RENDER_DC_THRESHOLD;
    let mut g = Gen(0xDEC1_0A14);

    // Randomized magnitudes whose limb counts straddle the split threshold, signed both ways;
    // every third value is all-ones limbs, which parks it on a power boundary.
    for round in 0..400 {
        let count = match round % 6 {
            0 => t - 1,
            1 => t,
            2 => t + 1,
            3 => 2 * t,
            4 => 3 * t + round % 7,
            _ => {
                let spread = usize::try_from(g.next() % u64::try_from(2 * t).unwrap()).unwrap();
                t + 1 + spread
            }
        };
        let mag = if round % 3 == 0 {
            vec![u32::MAX; count]
        } else {
            random_limbs_exact(&mut g, count)
        };
        let x = Magnus::from_parts(g.next() & 1 == 1, mag);
        assert_eq!(x.to_string(), peel_oracle(&x), "random {round}");
        assert_eq!(
            x.to_string_radix(Radix::Dec),
            peel_oracle(&x),
            "random {round}"
        );
    }

    // Decimal-text widths straddling the nine-digit chunk boundaries too, so the low half is
    // sometimes zero-padded and sometimes full width.
    for len in [
        1_usize, 8, 9, 10, 17, 18, 19, 36, 37, 512, 513, 1023, 1024, 1025, 2047, 2048,
    ] {
        let mut text = String::with_capacity(len);
        text.push('1');
        for _ in 1..len {
            text.push(char::from(b'0' + u8::try_from(g.next() % 10).unwrap()));
        }
        for signed in [text.clone(), format!("-{text}")] {
            let x = Magnus::parse_decimal(&signed).unwrap();
            assert_eq!(x.to_string(), signed, "text len {len}");
            assert_eq!(x.to_string(), peel_oracle(&x), "text len {len}");
        }
    }

    // Edges: zero, ±1, 10^k and 10^k − 1 through k = 2000 (past every split width), and the
    // i64/u64 boundaries.
    for (x, want) in [
        (Magnus::zero(), "0".to_owned()),
        (Magnus::one(), "1".to_owned()),
        (m(-1), "-1".to_owned()),
        (m(i128::from(i64::MIN)), i64::MIN.to_string()),
        (m(i128::from(i64::MAX)), i64::MAX.to_string()),
        (Magnus::from_u64(u64::MAX), u64::MAX.to_string()),
        (-Magnus::from_u64(u64::MAX), format!("-{}", u64::MAX)),
    ] {
        assert_eq!(x.to_string(), want, "boundary {want}");
        assert_eq!(x.to_string(), peel_oracle(&x), "boundary {want}");
    }
    for k in 0..=2000 {
        let power = dec(&format!("1{}", "0".repeat(k)));
        let power_text = format!("1{}", "0".repeat(k));
        assert_eq!(power.to_string(), power_text, "10^{k}");
        assert_eq!(power.to_string(), peel_oracle(&power), "10^{k}");
        assert_eq!(
            (-power.clone()).to_string(),
            format!("-{power_text}"),
            "-10^{k}"
        );
        assert_eq!(
            (-power.clone()).to_string(),
            peel_oracle(&-power.clone()),
            "-10^{k}"
        );
        if k > 0 {
            let minus = &power - &Magnus::one();
            let minus_text = "9".repeat(k);
            assert_eq!(minus.to_string(), minus_text, "10^{k} - 1");
            assert_eq!(minus.to_string(), peel_oracle(&minus), "10^{k} - 1");
            assert_eq!(
                (-minus.clone()).to_string(),
                format!("-{minus_text}"),
                "-(10^{k} - 1)"
            );
            assert_eq!(
                (-minus.clone()).to_string(),
                peel_oracle(&-minus.clone()),
                "-(10^{k} - 1)"
            );
        }
    }
}

#[test]
fn malformed_text_is_rejected() {
    for bad in [
        "", "+", "-", " 1", "1 ", "1_0", "0x10", "12a", "--1", "+-1", "１２", "1.0", "\u{0}",
    ] {
        assert_eq!(
            Magnus::parse_decimal(bad),
            Err(MagnusError::Malformed),
            "{bad:?}"
        );
    }
    assert_eq!(
        Magnus::parse_radix("2", Radix::Bin),
        Err(MagnusError::Malformed)
    );
    assert_eq!(
        Magnus::parse_radix("8", Radix::Oct),
        Err(MagnusError::Malformed)
    );
    assert_eq!(
        Magnus::parse_radix("g", Radix::Hex),
        Err(MagnusError::Malformed)
    );
    assert_eq!(
        Magnus::parse_radix("0x1", Radix::Hex),
        Err(MagnusError::Malformed)
    );
    assert_eq!(
        Magnus::parse_radix("", Radix::Hex),
        Err(MagnusError::Malformed)
    );
}

#[test]
fn error_display_is_stable() {
    assert_eq!(MagnusError::DivisionByZero.to_string(), "division by zero");
    assert_eq!(
        MagnusError::NegativeExponent.to_string(),
        "negative exponent"
    );
    let boxed: Box<dyn std::error::Error> = Box::new(MagnusError::NotFinite);
    assert!(boxed.to_string().contains("NaN"));
}

// ---- bitwise on wide and negative values --------------------------------------------------

#[test]
fn bitwise_identities_on_wide_values() {
    let mut g = Gen(15);
    for _ in 0..500 {
        let x = &(&m(g.signed(B120)) * &m(g.signed(B120))) * &m(g.signed(B120));
        let y = &(&m(g.signed(B120)) * &m(g.signed(B120))) * &m(g.signed(B120));
        let all_ones = m(-1);
        assert_eq!(x.bit_and(&all_ones), x);
        assert_eq!(x.bit_or(&Magnus::zero()), x);
        assert_eq!(x.bit_xor(&x), Magnus::zero());
        assert_eq!(x.bit_xor(&all_ones), x.bit_not());
        assert_eq!(x.bit_not().bit_not(), x);
        // De Morgan and the sum identity x + y == (x ^ y) + 2 (x & y).
        assert_eq!(x.bit_and(&y).bit_not(), x.bit_not().bit_or(&y.bit_not()));
        let two_and = x.bit_and(&y).shl(1).unwrap();
        assert_eq!(&x + &y, &x.bit_xor(&y) + &two_and);
    }
    let p200 = Magnus::one().shl(200).unwrap();
    assert_eq!((-p200.clone()).bit_and(&m(-1)), -p200.clone());
    assert_eq!((-p200.clone()).bit_or(&m(1)), &(-p200.clone()) + &m(1));
    assert_eq!(p200.bit_not(), &(-p200) - &m(1));
}

#[test]
fn add_sub_mag_block_boundaries_and_carry_chains() {
    let ref_add = |a: &[u32], b: &[u32]| -> Vec<u32> {
        let len = a.len().max(b.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0_u64;
        for i in 0..len {
            let sum = u64::from(a.get(i).copied().unwrap_or(0))
                + u64::from(b.get(i).copied().unwrap_or(0))
                + carry;
            out.push(super::lo(sum));
            carry = sum >> 32;
        }
        if carry != 0 {
            out.push(super::lo(carry));
        }
        out
    };
    let rand_magnus = |g: &mut Gen, len: usize| -> Magnus {
        let mut mag = Vec::with_capacity(len);
        for _ in 0..len {
            mag.push(super::lo(g.next()));
        }
        Magnus::from_parts(false, mag)
    };
    let lengths = [0_usize, 1, 2, 3, 7, 15, 16, 17, 18, 19, 31, 32, 33, 48, 49];
    // Full-limb ripple carry and borrow chains across 16-limb blocks, 2-limb pairs, and 1-limb tails.
    for &la in &lengths {
        let max_a = vec![u32::MAX; la];
        for &lb in &lengths {
            let ones_b = if lb == 0 {
                Vec::new()
            } else {
                let mut v = vec![0_u32; lb];
                v[0] = 1;
                v[lb - 1] |= 1;
                v
            };
            let sum = super::add_mag(&max_a, &ones_b);
            assert_eq!(sum, ref_add(&max_a, &ones_b), "ripple add {la} + {lb}");
            assert_eq!(
                super::sub_mag(&sum, &ones_b),
                max_a,
                "ripple sub ({la}+{lb}) - {lb}"
            );
            assert_eq!(
                super::sub_mag(&sum, &max_a),
                ones_b,
                "ripple sub ({la}+{lb}) - {la}"
            );
        }
    }
    // Random multi-block limbs and signed subtraction without right-hand clone.
    let mut g = Gen(99);
    for &la in &lengths {
        for &lb in &[0_usize, 1, 2, 15, 16, 17, 33] {
            let a = rand_magnus(&mut g, la);
            let b = rand_magnus(&mut g, lb);
            assert_eq!(super::add_mag(&a.mag, &b.mag), ref_add(&a.mag, &b.mag));
            let sum = &a + &b;
            assert_eq!(&sum - &b, a);
            assert_eq!(&sum - &a, b);
            assert_eq!(&a - &Magnus::zero(), a);
            assert_eq!(&Magnus::zero() - &a, -a.clone());
            assert_eq!(&a - &a, Magnus::zero());
        }
    }
}

#[test]
fn mul_mag_small_single_and_lopsided_matches_schoolbook() {
    let mut g = Gen(101);
    for len in [0_usize, 1, 2, 16, 17, 33, 64] {
        let mut mag = Vec::with_capacity(len);
        for _ in 0..len {
            mag.push(super::lo(g.next()));
        }
        let a = Magnus::from_parts(false, mag);
        for factor in [0_u32, 1, 2, 13_999, u32::MAX] {
            let b = [factor];
            assert_eq!(
                super::mul_mag_small(&a.mag, &b),
                super::mul_mag_schoolbook(&a.mag, &b),
                "single-limb mul len={len} factor={factor}"
            );
            assert_eq!(
                super::mul_mag_small(&b, &a.mag),
                super::mul_mag_schoolbook(&b, &a.mag),
                "commuted single-limb mul len={len} factor={factor}"
            );
        }
        // Lopsided multi-limb operand with embedded zero limbs.
        let sparse = [u32::MAX, 0, 7, 0, u32::MAX];
        assert_eq!(
            super::mul_mag_small(&a.mag, &sparse),
            super::mul_mag_schoolbook(&a.mag, &sparse)
        );
        assert_eq!(
            super::mul_mag_small(&sparse, &a.mag),
            super::mul_mag_schoolbook(&sparse, &a.mag)
        );
    }
}

#[test]
fn isqrt_rem_and_rounded_cover_small_u128_and_wide_values() {
    assert_eq!(m(-1).isqrt_rem(), None);
    assert_eq!(m(-1).isqrt_rounded(), None);
    assert_eq!(
        Magnus::zero().isqrt_rem(),
        Some((Magnus::zero(), Magnus::zero()))
    );
    assert_eq!(Magnus::zero().isqrt_rounded(), Some(Magnus::zero()));

    for n in 0_u128..=200 {
        let value = Magnus::from_u128(n);
        let (root, rem) = value.isqrt_rem().unwrap();
        let expected_root = n.isqrt();
        let expected_rem = n - expected_root * expected_root;
        assert_eq!(root, Magnus::from_u128(expected_root));
        assert_eq!(rem, Magnus::from_u128(expected_rem));
        let rounded = value.isqrt_rounded().unwrap();
        let expected_rounded = expected_root + u128::from(expected_rem > expected_root);
        assert_eq!(rounded, Magnus::from_u128(expected_rounded));
    }

    // High-scale decimal exact square: 729 * 10^48 -> (27 * 10^24)^2.
    let pow48 = m(10).potentia(&m(48)).unwrap();
    let pow24 = m(10).potentia(&m(24)).unwrap();
    let exact_wide = &m(729) * &pow48;
    let expected_wide = &m(27) * &pow24;
    assert_eq!(
        exact_wide.isqrt_rem(),
        Some((expected_wide.clone(), Magnus::zero()))
    );
    assert_eq!(exact_wide.isqrt_rounded(), Some(expected_wide));

    // Non-perfect square above u128: 730 * 10^48 -> rounds up to 27018512172212592061746834.
    let non_square = &m(730) * &pow48;
    let (floor_root, rem) = non_square.isqrt_rem().unwrap();
    let expected_floor = Magnus::parse_decimal("27018512172212592061746833").unwrap();
    assert_eq!(floor_root, expected_floor);
    assert!(rem > floor_root);
    assert_eq!(
        non_square.isqrt_rounded(),
        Some(Magnus::parse_decimal("27018512172212592061746834").unwrap())
    );

    // Boundary just below and just above a wide square: (root)^2 - 1 and (root)^2 + root + 1.
    let big_root = Magnus::one().shl(140).unwrap();
    let big_sq = &big_root * &big_root;
    assert_eq!(big_sq.isqrt_rounded(), Some(big_root.clone()));
    assert_eq!((&big_sq - &m(1)).isqrt_rounded(), Some(big_root.clone()));
    assert_eq!(
        (&big_sq + &big_root).isqrt_rounded(),
        Some(big_root.clone())
    );
    assert_eq!(
        (&(&big_sq + &big_root) + &m(1)).isqrt_rounded(),
        Some(&big_root + &m(1))
    );
}

// ---- gcd ---------------------------------------------------------------------------------

#[test]
fn gcd_signs_zeros_and_identities() {
    let zero = Magnus::zero();
    assert_eq!(zero.gcd(&zero), zero);
    assert_eq!(m(0).gcd(&m(-7)), m(7));
    assert_eq!(m(-7).gcd(&m(0)), m(7));
    assert_eq!(m(12).gcd(&m(-18)), m(6));
    assert_eq!(m(-12).gcd(&m(18)), m(6));
    assert_eq!(m(-12).gcd(&m(-18)), m(6));
    assert_eq!(m(7).gcd(&m(13)), m(1));
    assert_eq!(m(17).gcd(&m(17)), m(17));
    assert_eq!(m(-17).gcd(&m(17)), m(17));
    assert!(m(-12).gcd(&m(-18)).to_i128().is_some_and(|g| g >= 0));
    assert_eq!((&m(0) - &m(5)).gcd(&m(0)), m(5));
}

#[test]
fn gcd_common_and_coprime_factors_wider_than_u64() {
    // 2^200 and 3^90 are both wider than u64; their product is the common factor.
    let p = Magnus::one().shl(200).unwrap();
    let q = m(3).potentia(&m(90)).unwrap();
    let d = &p * &q;
    let x = &d * &m(5);
    let y = &d * &m(7);
    assert_eq!(x.gcd(&y), d);
    assert_eq!((-x.clone()).gcd(&y), d);
    assert_eq!(x.gcd(&(-y.clone())), d);
    // Coprime multipliers of a shared factor: gcd is the factor, not the product.
    let z = &(&d * &m(5)) * &m(11);
    assert_eq!((&d * &m(5)).gcd(&z), &d * &m(5));
    // No common factor at all beyond 1.
    let a = Magnus::parse_decimal("340282366920938463463374607431768211456").unwrap();
    assert_eq!(a.gcd(&(&a + &m(1))), m(1));
    // Common power of two crossing many limbs.
    let e = Magnus::one().shl(97).unwrap();
    assert_eq!((&e * &m(9)).gcd(&(&e * &m(15))), &e * &m(3));
    assert_eq!((&e * &m(9)).gcd(&(&e * &m(8))), e);
}

#[test]
fn prop_gcd_matches_i128_and_divides_both() {
    let mut g = Gen(21);
    for _ in 0..ITER {
        let (a, b) = (g.signed(B120), g.signed(B120));
        let (x, y) = (m(a), m(b));
        let got = x.gcd(&y);
        let (mut u, mut v) = (a.unsigned_abs(), b.unsigned_abs());
        while v != 0 {
            let t = u % v;
            u = v;
            v = t;
        }
        assert_eq!(got, Magnus::from_u128(u));
        assert!(!got.is_negative());
        if !got.is_zero() {
            assert!(x.mod_floor(&got).unwrap().is_zero());
            assert!(y.mod_floor(&got).unwrap().is_zero());
        }
    }
}
