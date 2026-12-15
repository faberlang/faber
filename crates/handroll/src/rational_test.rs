use super::*;
use std::collections::HashSet;

fn pair(n: i64, d: i64) -> Rational {
    Rational::new(Magnus::from_i64(n), Magnus::from_i64(d)).unwrap()
}

#[test]
fn rational_sign_reduction_and_hash() {
    let negative = pair(-2, 4);
    assert_eq!(negative.numerator(), &Magnus::from_i64(-1));
    assert_eq!(negative.denominator(), &Magnus::from_i64(2));
    let set: HashSet<_> = [negative.clone(), pair(2, -4), pair(-3, 6)]
        .into_iter()
        .collect();
    assert_eq!(set.len(), 1);
    assert!(set.contains(&negative));
    assert_eq!(pair(-2, -4), pair(1, 2));
    assert_ne!(pair(-1, 2), pair(1, 2));
}

#[test]
fn rational_zero_and_invalid_inputs() {
    assert_eq!(pair(0, -99), pair(0, 1));
    assert_eq!(pair(0, -99).denominator(), &Magnus::one());
    for n in [0, 1, -1] {
        assert_eq!(
            Rational::new(Magnus::from_i64(n), Magnus::zero()),
            Err(MagnusError::DivisionByZero)
        );
    }
    for text in ["", "-", "12x"] {
        assert_eq!(Magnus::parse_decimal(text), Err(MagnusError::Malformed));
    }
}

#[test]
fn rational_large_common_factor() {
    let factor =
        Magnus::parse_decimal("12345678901234567890123456789012345678901234567890").unwrap();
    let r = Rational::new(
        &factor * &Magnus::from_i64(-35),
        &factor * &Magnus::from_i64(21),
    )
    .unwrap();
    assert_eq!(r.numerator(), &Magnus::from_i64(-5));
    assert_eq!(r.denominator(), &Magnus::from_i64(3));
}

#[test]
fn rational_text_roundtrips() {
    for (input, output) in [
        ("-7", "-7/1"),
        ("3/4", "3/4"),
        ("0.1", "1/10"),
        ("+6/-8", "-3/4"),
        ("-0.00", "0/1"),
        ("3", "3/1"),
        (".5e+2", "50/1"),
        ("5.e-2", "1/20"),
        (
            "123456789012345678901234567890/10",
            "12345678901234567890123456789/1",
        ),
    ] {
        let value: Rational = input.parse().unwrap();
        assert_eq!(value.to_string(), output, "{input}");
        assert_eq!(output.parse::<Rational>().unwrap(), value);
    }
    for input in [
        "", "+", ".", "1/0", "0/0", "1/2x", "1/2/3", "1.2/3", "NaN", "inf", "-inf", "1e", "1e2x",
        "1..2", " 1", "1_0",
    ] {
        assert!(input.parse::<Rational>().is_err(), "{input:?}");
    }
}

#[test]
fn rational_arithmetic_signed_grid() {
    for a in -4..=4 {
        for b in 1..=4 {
            for c in -4..=4 {
                for d in 1..=4 {
                    let x = pair(a, b);
                    let y = pair(c, d);
                    assert_eq!(-&x, pair(-a, b));
                    assert_eq!(&x + &y, pair(a * d + c * b, b * d));
                    assert_eq!(&x - &y, pair(a * d - c * b, b * d));
                    assert_eq!(&x * &y, pair(a * c, b * d));
                    if c == 0 {
                        assert_eq!(x.div_exact(&y), Err(MagnusError::DivisionByZero));
                        assert_eq!(x.div_mod_floor(&y), Err(MagnusError::DivisionByZero));
                        assert_eq!(x.div_floor(&y), Err(MagnusError::DivisionByZero));
                        assert_eq!(x.mod_floor(&y), Err(MagnusError::DivisionByZero));
                        continue;
                    }
                    assert_eq!(x.div_exact(&y).unwrap(), pair(a * d, b * c));
                    let (q, r) = x.div_mod_floor(&y).unwrap();
                    let q_expected = (a * d).div_euclid(b * c)
                        - i64::from(b * c < 0 && (a * d).rem_euclid(b * c) != 0);
                    assert_eq!(q, Magnus::from_i64(q_expected));
                    assert_eq!(
                        x,
                        &(&Rational::new(q.clone(), Magnus::one()).unwrap() * &y) + &r
                    );
                    assert_eq!(x.div_floor(&y).unwrap(), q);
                    assert_eq!(x.mod_floor(&y).unwrap(), r);
                    assert!(r.numerator().is_zero() || r.numerator().is_negative() == (c < 0));
                    assert!(
                        r.numerator().to_i128().unwrap().abs() * i128::from(d)
                            < i128::from(c.abs()) * r.denominator().to_i128().unwrap()
                    );
                }
            }
        }
    }
}

#[test]
fn rational_arithmetic_cancellation() {
    let third = pair(1, 3);
    let mut sum = pair(0, 1);
    for n in 1..=300 {
        sum = sum + &third;
        assert_eq!(sum, pair(n, 3));
    }
    let huge =
        Magnus::parse_decimal("123456789012345678901234567890123456789012345678901234567891")
            .unwrap();
    let a = Rational::new(huge.clone(), Magnus::from_i64(7)).unwrap();
    let b = Rational::new(Magnus::from_i64(7), huge).unwrap();
    assert_eq!(&a * &b, pair(1, 1));
    assert_eq!(a.div_exact(&a).unwrap(), pair(1, 1));
    assert_eq!(-pair(0, 9), pair(0, 1));
}

#[test]
fn rational_ordering() {
    use std::collections::BTreeSet;
    let values = [
        pair(-4, 3),
        pair(-1, 2),
        pair(0, 1),
        pair(1, 3),
        pair(1, 2),
        pair(4, 3),
    ];
    for (i, a) in values.iter().enumerate() {
        for (j, b) in values.iter().enumerate() {
            assert_eq!(a.cmp(b), i.cmp(&j));
            assert_eq!(a.partial_cmp(b), Some(i.cmp(&j)));
            assert_eq!((-a).cmp(&(-b)), j.cmp(&i));
            for c in &values {
                if a <= b && b <= c {
                    assert!(a <= c);
                }
            }
        }
    }
    let set: BTreeSet<_> = [pair(1, 2), pair(2, 4), pair(500_000_000, 1_000_000_001)]
        .into_iter()
        .collect();
    assert_eq!(set.len(), 2);
}

#[test]
fn rational_relative_tolerance_exact_boundary() {
    let base = Magnus::parse_decimal("1000000000000000000000000000000").unwrap();
    let scale = Magnus::from_i64(1_000_000_000);
    let bound = &base * &scale;
    let one = Magnus::one();
    let x = Rational::new(bound.clone(), Magnus::one()).unwrap();
    for (delta, expected) in [
        (&base - &one, true),
        (base.clone(), true),
        (&base + &one, false),
    ] {
        let y = Rational::new(&bound - &delta, Magnus::one()).unwrap();
        assert_eq!(x.is_close(&y), expected);
        assert_eq!(y.is_close(&x), expected);
        assert_eq!((-&x).is_close(&(-&y)), expected);
    }
    assert!(pair(0, 3).is_close(&pair(0, 1)));
    assert!(!pair(0, 1).is_close(&pair(1, 1_000_000_000)));
    assert!(!pair(-1, 1).is_close(&pair(1, 1)));
    assert!(pair(1, 2).is_close(&pair(500_000_000, 1_000_000_001)));
    assert_ne!(pair(1, 2), pair(500_000_000, 1_000_000_001));
}

#[test]
fn rational_power_signed_and_limits() {
    let exp = Magnus::from_i64;
    assert_eq!(pair(2, 3).potentia(&exp(-2)), Ok(pair(9, 4)));
    assert_eq!(pair(-2, 3).potentia(&exp(-3)), Ok(pair(-27, 8)));
    assert_eq!(pair(-2, 3).potentia(&exp(2)), Ok(pair(4, 9)));
    assert_eq!(pair(0, 1).potentia(&exp(0)), Ok(pair(1, 1)));
    assert_eq!(
        pair(0, 1).potentia(&exp(-1)),
        Err(MagnusError::DivisionByZero)
    );
    assert_eq!(
        pair(2, 3).potentia_within(&exp(-2), 3),
        Err(MagnusError::CeilingExceeded)
    );
    assert_eq!(pair(2, 3).potentia_within(&exp(-2), 4), Ok(pair(9, 4)));
    assert_eq!(
        pair(1, 1).potentia_within(&exp(0), 0),
        Err(MagnusError::CeilingExceeded)
    );
    assert_eq!(
        pair(0, 1).potentia_within(&exp(-1), 0),
        Err(MagnusError::DivisionByZero)
    );
    let huge = Magnus::parse_decimal("18446744073709551617").unwrap();
    for e in [huge.clone(), -huge.clone()] {
        assert_eq!(pair(1, 1).potentia(&e), Ok(pair(1, 1)));
        assert_eq!(pair(-1, 1).potentia(&e), Ok(pair(-1, 1)));
        assert_eq!(pair(2, 3).potentia(&e), Err(MagnusError::Unrepresentable));
    }
    assert_eq!(pair(-1, 1).potentia(&(&huge + &exp(1))), Ok(pair(1, 1)));
}

#[test]
fn rational_unary_helpers() {
    for (n, sign) in [(-3, -1), (0, 0), (3, 1)] {
        let r = pair(n, 2);
        assert_eq!(r.sign(), sign);
        assert_eq!(r.abs(), pair(n.abs(), 2));
        if n == 0 {
            assert_eq!(r.reciprocal(), Err(MagnusError::DivisionByZero));
        } else {
            assert_eq!(r.reciprocal().unwrap(), pair(2, n));
        }
    }
}

#[test]
fn rational_rounding() {
    for (n, floor, ceil, trunc, nearest) in [
        (-5, -3, -2, -2, -2),
        (-3, -2, -1, -1, -2),
        (-1, -1, 0, 0, 0),
        (0, 0, 0, 0, 0),
        (1, 0, 1, 0, 0),
        (3, 1, 2, 1, 2),
        (5, 2, 3, 2, 2),
        (-4, -2, -2, -2, -2),
        (4, 2, 2, 2, 2),
    ] {
        let r = pair(n, 2);
        assert_eq!(r.floor(), Magnus::from_i64(floor));
        assert_eq!(r.ceil(), Magnus::from_i64(ceil));
        assert_eq!(r.trunc(), Magnus::from_i64(trunc));
        assert_eq!(r.round_ties_even(), Magnus::from_i64(nearest));
    }
    for (n, expected) in [
        ("36893488147419103233", "18446744073709551616"),
        ("36893488147419103235", "18446744073709551618"),
        ("-36893488147419103233", "-18446744073709551616"),
        ("-36893488147419103235", "-18446744073709551618"),
    ] {
        let r = Rational::new(Magnus::parse_decimal(n).unwrap(), Magnus::from_i64(2)).unwrap();
        assert_eq!(
            r.round_ties_even(),
            Magnus::parse_decimal(expected).unwrap()
        );
    }
    for (n, nearest) in [(1, 0), (2, 1), (-1, 0), (-2, -1)] {
        assert_eq!(pair(n, 3).round_ties_even(), Magnus::from_i64(nearest));
    }
}

#[test]
fn rational_decimal_bridge() {
    let tenth = Rational::from_scaled_decimal(10_000_000, 8);
    assert_eq!(tenth, pair(1, 10));
    assert_eq!(tenth.to_scaled_i64(8), Some(10_000_000));
    assert_eq!(pair(1, 3).to_scaled_i64(8), Some(33_333_333));
    assert_eq!(pair(-2, 3).to_scaled_i64(8), Some(-66_666_667));
    for (n, expected) in [(1, 0), (3, 2), (5, 2), (-1, 0), (-3, -2), (-5, -2)] {
        assert_eq!(pair(n, 2).to_scaled_i64(0), Some(expected));
    }
    let wide = Rational::from_scaled_decimal(i128::MAX, 38);
    assert_eq!(wide.numerator(), &Magnus::from_i128(i128::MAX));
    assert_eq!(wide.to_scaled_i64(0), Some(2));
    for (text, expected) in [
        ("18446744073709551614", Some(i64::MAX)),
        ("18446744073709551615", None),
        ("-18446744073709551616", Some(i64::MIN)),
        ("-18446744073709551617", Some(i64::MIN)),
        ("-18446744073709551619", None),
    ] {
        let r = Rational::new(Magnus::parse_decimal(text).unwrap(), Magnus::from_i64(2)).unwrap();
        assert_eq!(r.to_scaled_i64(0), expected, "{text}");
    }
}
