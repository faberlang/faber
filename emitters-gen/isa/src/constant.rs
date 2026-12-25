//! Constant encoding shared by the sealed-LIR → Norma bridge and unit tests.

use radix_lir::Constant;

/// Bridge-encoded representation of a `radix_lir::Constant`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum EncodedConstant {
    I8(i64),
    I16(i64),
    I32(i64),
    I64(i64),
    I128(String),
    F32(String),
    F64(String),
    NullPtr,
}

pub(crate) fn encode(v: Constant) -> Result<EncodedConstant, String> {
    Ok(match v {
        Constant::I8(value) => EncodedConstant::I8(value.into()),
        Constant::I16(value) => EncodedConstant::I16(value.into()),
        Constant::I32(value) => EncodedConstant::I32(value.into()),
        Constant::I64(value) => EncodedConstant::I64(value),
        Constant::I128(value) => EncodedConstant::I128(value.to_string()),
        Constant::F32(value) => {
            let bits = value.to_bits();
            // The generated f32 consumer quiets NaNs, so refuse signalling NaNs.
            if value.is_nan() && bits & 0x0040_0000 == 0 {
                return Err("signalling f32 NaN cannot be represented losslessly".into());
            }
            let raw = if value.is_nan() {
                let widened = ((u64::from(bits & 0x8000_0000)) << 32)
                    | 0x7ff8_0000_0000_0000
                    | (u64::from(bits & 0x003f_ffff) << 29);
                format!("+nan.0x{widened:016x}")
            } else if value.is_infinite() {
                if value.is_sign_negative() {
                    "-inf.0"
                } else {
                    "+inf.0"
                }
                .into()
            } else {
                format!("{value:?}")
            };
            EncodedConstant::F32(raw)
        }
        Constant::F64(value) => EncodedConstant::F64(if value.is_nan() {
            format!("+nan.0x{:016x}", value.to_bits())
        } else if value.is_infinite() {
            if value.is_sign_negative() {
                "-inf.0"
            } else {
                "+inf.0"
            }
            .into()
        } else {
            format!("{value:?}")
        }),
        Constant::NullPtr => EncodedConstant::NullPtr,
    })
}

#[cfg(test)]
#[path = "constant_test.rs"]
mod tests;
