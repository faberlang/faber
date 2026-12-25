use super::{EncodedConstant, encode};
use radix_lir::Constant;

#[test]
fn f32_signalling_nan_is_refused() {
    let expected = Err("signalling f32 NaN cannot be represented losslessly".to_string());
    assert_eq!(encode(Constant::F32(f32::from_bits(0x7f80_0001))), expected);
    assert_eq!(encode(Constant::F32(f32::from_bits(0xff80_0001))), expected);
}

#[test]
fn f32_quiet_nan_widens_preserving_sign_and_payload() {
    assert_eq!(
        encode(Constant::F32(f32::from_bits(0x7fc0_0000))),
        Ok(EncodedConstant::F32("+nan.0x7ff8000000000000".to_string()))
    );
    assert_eq!(
        encode(Constant::F32(f32::from_bits(0x7fc0_0001))),
        Ok(EncodedConstant::F32("+nan.0x7ff8000020000000".to_string()))
    );
    assert_eq!(
        encode(Constant::F32(f32::from_bits(0xffc0_0000))),
        Ok(EncodedConstant::F32("+nan.0xfff8000000000000".to_string()))
    );
}

#[test]
fn f32_finite_and_infinite_values() {
    assert_eq!(
        encode(Constant::F32(1.5)),
        Ok(EncodedConstant::F32("1.5".to_string()))
    );
    assert_eq!(
        encode(Constant::F32(f32::INFINITY)),
        Ok(EncodedConstant::F32("+inf.0".to_string()))
    );
    assert_eq!(
        encode(Constant::F32(f32::NEG_INFINITY)),
        Ok(EncodedConstant::F32("-inf.0".to_string()))
    );
}

#[test]
fn f64_nan_bits_preserved_without_refusal_plus_finite_and_inf() {
    assert_eq!(
        encode(Constant::F64(f64::from_bits(0x7ff0_0000_0000_0001))),
        Ok(EncodedConstant::F64("+nan.0x7ff0000000000001".to_string()))
    );
    assert_eq!(
        encode(Constant::F64(f64::from_bits(0x7ff8_0000_0000_0000))),
        Ok(EncodedConstant::F64("+nan.0x7ff8000000000000".to_string()))
    );
    assert_eq!(
        encode(Constant::F64(1.5)),
        Ok(EncodedConstant::F64("1.5".to_string()))
    );
    assert_eq!(
        encode(Constant::F64(f64::INFINITY)),
        Ok(EncodedConstant::F64("+inf.0".to_string()))
    );
    assert_eq!(
        encode(Constant::F64(f64::NEG_INFINITY)),
        Ok(EncodedConstant::F64("-inf.0".to_string()))
    );
}

#[test]
fn i128_values_encoded_as_decimal_strings() {
    assert_eq!(
        encode(Constant::I128(1i128 << 100)),
        Ok(EncodedConstant::I128(
            "1267650600228229401496703205376".to_string()
        ))
    );
    assert_eq!(
        encode(Constant::I128(i128::MIN)),
        Ok(EncodedConstant::I128(
            "-170141183460469231731687303715884105728".to_string()
        ))
    );
}

#[test]
fn narrow_ints_widened_to_i64_and_null_ptr_passthrough() {
    assert_eq!(encode(Constant::I8(-128)), Ok(EncodedConstant::I8(-128)));
    assert_eq!(
        encode(Constant::I16(32767)),
        Ok(EncodedConstant::I16(32767))
    );
    assert_eq!(
        encode(Constant::I32(-2_147_483_648)),
        Ok(EncodedConstant::I32(-2_147_483_648))
    );
    assert_eq!(
        encode(Constant::I64(i64::MIN)),
        Ok(EncodedConstant::I64(i64::MIN))
    );
    assert_eq!(encode(Constant::NullPtr), Ok(EncodedConstant::NullPtr));
}
