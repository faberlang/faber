use super::*;

fn width_u16(value: &Sexp) -> Result<u16, HirArtifactError> {
    u16::try_from(decode_u64(value)?).map_err(|_| invalid("numeric width overflow"))
}

fn width_u8(value: &Sexp) -> Result<u8, HirArtifactError> {
    u8::try_from(decode_u64(value)?).map_err(|_| invalid("numeric width overflow"))
}

// Width leaves: marker atoms for the named widths, nodes for the parameterized
// carriers. Each payload node accepts only values its canonical constructor
// admits, so a wire form never silently renames a width.

/// Encode a numeric width as its canonical marker atom or parameterized node.
pub fn encode_numeric_width(value: NumericWidth) -> Sexp {
    use radix_types::NumericWidth as W;
    match value {
        W::I8 => Sexp::Symbol("i8".into()),
        W::I16 => Sexp::Symbol("i16".into()),
        W::I32 => Sexp::Symbol("i32".into()),
        W::I64 => Sexp::Symbol("i64".into()),
        W::U8 => Sexp::Symbol("u8".into()),
        W::U16 => Sexp::Symbol("u16".into()),
        W::U32 => Sexp::Symbol("u32".into()),
        W::U64 => Sexp::Symbol("u64".into()),
        W::F16 => Sexp::Symbol("f16".into()),
        W::BF16 => Sexp::Symbol("bf16".into()),
        W::F32 => Sexp::Symbol("f32".into()),
        W::F64 => Sexp::Symbol("f64".into()),
        W::D64 => Sexp::Symbol("d64".into()),
        W::Inf => Sexp::Symbol("inf".into()),
        W::SignedBits(bits) => node("signed-bits", [encode_u64(u64::from(bits))]),
        W::UnsignedBits(bits) => node("unsigned-bits", [encode_u64(u64::from(bits))]),
        W::FloatBits(format) => node(
            "float-bits",
            [
                Sexp::Bool(format.sign_bits() == 1),
                encode_u64(u64::from(format.exp_bits())),
                encode_u64(u64::from(format.mant_bits())),
            ],
        ),
        W::DecimalBits(format) => node(
            "decimal-bits",
            [
                encode_u64(u64::from(format.bits())),
                encode_u64(u64::from(format.scale())),
            ],
        ),
    }
}

/// Decode a numeric width atom or parameterized node.
///
/// # Errors
/// Rejects unknown markers, wrong arity, out-of-range extents, and
/// non-canonical payload widths that a named marker must spell instead.
pub fn decode_numeric_width(value: &Sexp) -> Result<NumericWidth, HirArtifactError> {
    use radix_types::NumericWidth as W;
    match value {
        Sexp::Symbol(text) => match text.as_str() {
            "i8" => Ok(W::I8),
            "i16" => Ok(W::I16),
            "i32" => Ok(W::I32),
            "i64" => Ok(W::I64),
            "u8" => Ok(W::U8),
            "u16" => Ok(W::U16),
            "u32" => Ok(W::U32),
            "u64" => Ok(W::U64),
            "f16" => Ok(W::F16),
            "bf16" => Ok(W::BF16),
            "f32" => Ok(W::F32),
            "f64" => Ok(W::F64),
            "d64" => Ok(W::D64),
            "inf" => Ok(W::Inf),
            _ => Err(invalid("unknown numeric width")),
        },
        Sexp::List(_) => {
            let (tag, args) = index_tag(value)?;
            match (tag, args) {
                ("signed-bits", [bits]) => match W::signed_int(width_u16(bits)?) {
                    Some(width @ W::SignedBits(_)) => Ok(width),
                    _ => Err(invalid("non-canonical signed width")),
                },
                ("unsigned-bits", [bits]) => match W::unsigned_int(width_u16(bits)?) {
                    Some(width @ W::UnsignedBits(_)) => Ok(width),
                    _ => Err(invalid("non-canonical unsigned width")),
                },
                ("float-bits", [Sexp::Bool(signed), exp, mant]) => {
                    match W::float_bits(*signed, width_u8(exp)?, width_u8(mant)?) {
                        Some(width @ W::FloatBits(_)) => Ok(width),
                        _ => Err(invalid("non-canonical float width")),
                    }
                }
                ("decimal-bits", [bits, scale]) => {
                    match W::decimal_bits(width_u8(bits)?, width_u8(scale)?) {
                        Some(width @ W::DecimalBits(_)) => Ok(width),
                        _ => Err(invalid("non-canonical decimal width")),
                    }
                }
                _ => Err(invalid("unexpected numeric width tag or arity")),
            }
        }
        _ => Err(invalid("unknown numeric width")),
    }
}

/// Encode a raw-bits width as its canonical marker atom or parameterized node.
pub fn encode_bits_width(value: BitsWidth) -> Sexp {
    use radix_types::BitsWidth as B;
    match value {
        B::B8 => Sexp::Symbol("b8".into()),
        B::B16 => Sexp::Symbol("b16".into()),
        B::B32 => Sexp::Symbol("b32".into()),
        B::B64 => Sexp::Symbol("b64".into()),
        B::Width(bits) => node("bits-width", [encode_u64(u64::from(bits))]),
    }
}

/// Decode a raw-bits width atom or parameterized node.
///
/// # Errors
/// Rejects unknown markers, wrong arity, out-of-range extents, and
/// non-canonical payload widths that a marker must spell instead.
pub fn decode_bits_width(value: &Sexp) -> Result<BitsWidth, HirArtifactError> {
    use radix_types::BitsWidth as B;
    match value {
        Sexp::Symbol(text) => match text.as_str() {
            "b8" => Ok(B::B8),
            "b16" => Ok(B::B16),
            "b32" => Ok(B::B32),
            "b64" => Ok(B::B64),
            _ => Err(invalid("unknown bits width")),
        },
        Sexp::List(_) => {
            let (tag, args) = index_tag(value)?;
            match (tag, args) {
                ("bits-width", [bits]) => match B::from_bits(width_u16(bits)?) {
                    Some(width @ B::Width(_)) => Ok(width),
                    _ => Err(invalid("non-canonical bits width")),
                },
                _ => Err(invalid("unexpected bits width tag or arity")),
            }
        }
        _ => Err(invalid("unknown bits width")),
    }
}

/// Encode a policy inference hole as an unsigned offset atom.
pub fn encode_policy_var(value: PolicyVar) -> Sexp {
    encode_u64(value.to_index() as u64)
}

/// Decode a policy inference hole offset.
///
/// # Errors
/// Rejects non-unsigned atoms and offsets outside `usize`.
pub fn decode_policy_var(value: &Sexp) -> Result<PolicyVar, HirArtifactError> {
    usize::try_from(decode_u64(value)?)
        .map(PolicyVar::from_index)
        .map_err(|_| invalid("policy variable overflow"))
}
