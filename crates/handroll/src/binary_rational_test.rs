use super::*;

fn ratio(n: i64, d: u64) -> crate::Rational {
    crate::Rational::new(Magnus::from_i64(n), Magnus::from_u64(d)).unwrap()
}

#[test]
fn rational_binary_import_classifies_and_preserves_bits() {
    for bits in 0_u16..=u16::MAX {
        let imported = crate::Rational::from_f16_bits(bits);
        let exponent = (bits >> 10) & 31;
        if exponent == 31 {
            continue;
        }
        let BinaryImport::Finite(r) = imported else {
            panic!("finite {bits:x}")
        };
        let v = r
            .round_binary(BinaryFormat {
                mantissa_bits: 11,
                emin: -14,
                emax: 15,
            })
            .unwrap();
        let expected = if bits & 0x7fff == 0 { 0 } else { bits };
        let BinaryImport::Finite(back) = crate::Rational::from_f64(v) else {
            panic!()
        };
        assert_eq!(r, back, "{expected:x}");
    }
    assert_eq!(
        crate::Rational::from_f64(f64::INFINITY),
        BinaryImport::PositiveInfinity
    );
    assert_eq!(
        crate::Rational::from_f64(f64::NEG_INFINITY),
        BinaryImport::NegativeInfinity
    );
    assert_eq!(crate::Rational::from_f64(f64::NAN), BinaryImport::NaN);
    assert_eq!(crate::Rational::from_bf16_bits(0x7fc0), BinaryImport::NaN);
    assert!(crate::Rational::from_binary_bits(4, false, 1, 1).is_none());
}

#[test]
fn rational_binary_rounding_boundaries() {
    let f = BinaryFormat {
        mantissa_bits: 11,
        emin: -14,
        emax: 15,
    };
    let bits = |r: crate::Rational| r.round_binary(f).unwrap().to_bits();
    assert_eq!(bits(ratio(1, 1 << 25)), 0.0_f64.to_bits());
    assert_eq!(bits(ratio(-1, 1 << 25)), (-0.0_f64).to_bits());
    assert_eq!(bits(ratio(3, 1 << 25)), (2.0_f64.powi(-23)).to_bits());
    assert_eq!(bits(ratio(2047, 1 << 25)), (2.0_f64.powi(-14)).to_bits());
    assert_eq!(bits(ratio(65520, 1)), f64::INFINITY.to_bits());
    let f32fmt = BinaryFormat {
        mantissa_bits: 24,
        emin: -126,
        emax: 127,
    };
    // Just above a binary32 midpoint, but below binary64's resolution there.
    let den = Magnus::one().shl(80).unwrap();
    let num = &(&den + &Magnus::one().shl(56).unwrap()) + &Magnus::one();
    let r = crate::Rational::new(num, den).unwrap();
    assert_eq!(
        (r.round_binary(f32fmt).unwrap() as f32).to_bits(),
        0x3f80_0001
    );
    assert_eq!(
        (r.round_binary(BinaryFormat {
            mantissa_bits: 53,
            emin: -1022,
            emax: 1023
        })
        .unwrap() as f32)
            .to_bits(),
        0x3f80_0000
    );
}

#[test]
fn rational_binary_parameterized_and_bfloat() {
    for bits in 0_u16..=u16::MAX {
        let BinaryImport::Finite(value) = crate::Rational::from_bf16_bits(bits) else {
            continue;
        };
        let rounded = value
            .round_binary(BinaryFormat {
                mantissa_bits: 8,
                emin: -126,
                emax: 127,
            })
            .unwrap();
        let BinaryImport::Finite(back) = crate::Rational::from_f64(rounded) else {
            panic!()
        };
        assert_eq!(value, back, "{bits:x}");
    }
    let BinaryImport::Finite(value) =
        crate::Rational::from_binary_bits(0b010_100, false, 3, 3).unwrap()
    else {
        panic!()
    };
    assert_eq!(value, ratio(3, 4));
    assert_eq!(
        value
            .round_binary(BinaryFormat {
                mantissa_bits: 4,
                emin: -2,
                emax: 3
            })
            .unwrap()
            .to_bits(),
        0.75_f64.to_bits()
    );
    assert_eq!(
        ratio(3, 2)
            .round_binary_exponent_only(3, 3, 7, true)
            .unwrap()
            .to_bits(),
        2.0_f64.to_bits()
    );
    assert!(
        ratio(1, 1)
            .round_binary_exponent_only(3, 1023, 7, true)
            .is_none()
    );
    assert!(
        ratio(1, 1)
            .round_binary(BinaryFormat {
                mantissa_bits: 1,
                emin: -2,
                emax: 3
            })
            .is_none()
    );
}

#[test]
fn rational_binary_conversion_does_not_apply_fold_ceiling() {
    let huge = Magnus::one().shl((1 << 20) + 1).unwrap();
    let near_one = &huge + &Magnus::one();
    let r = crate::Rational::new(near_one, huge).unwrap();
    let f = BinaryFormat {
        mantissa_bits: 53,
        emin: -1022,
        emax: 1023,
    };
    assert_eq!(r.round_binary(f).unwrap().to_bits(), 1.0_f64.to_bits());
}
