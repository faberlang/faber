//! Schema-1 AIR expression codec for scalar leaves, aggregates, calls, and
//! tensor forms.
//!
//! Owns round-trip encode/decode for [`AirExpr`] variants covered by issues
//! prior work and prior work: copy/unit, literals (including exact/symbolic floats and
//! materialize), unary/binary, field/index/range, plus array, tuple, record,
//! struct, call, tensor ops, scaled contraction, and shape-size. Nested
//! control flow (`block` / `if` / `match`) belongs to the functions-section
//! codec.
//!
//! Value handles are `vN`, type handles `tN`, index handles `iN`, and
//! definitions `(def N)`. Field names and size-parameter spellings resolve
//! through the caller's [`Interner`].

use radix_hir::DefId;
use radix_lexer::Interner;
use radix_sexp::sexp::Sexp;
use radix_types::{
    BuiltinAttentionPolicy, IndexId, NumericWidth, Primitive, TypeId,
    routed_contraction::RoutedContraction,
    scaled_contraction::{
        AxisSize, CountTerm, GroupWidth, ScaledContraction, ScaledEvidence, ScaledOperand,
        ScaledOrientation,
    },
};

use crate::nodes::{
    AirBinOp, AirExpr, AirFieldKey, AirLiteral, AirPermutation, AirStructField, AirSymConst,
    AirTensorOp, AirUnOp, AirValueId, IndexedScatterPolicy,
};
use crate::sexp::required_fields;

/// Failure while encoding or decoding an AIR expression payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExprCodecError {
    /// Payload is not a nonempty list headed by a symbol.
    InvalidForm,
    /// Expression head is outside this codec's admitted set.
    UnsupportedExpr {
        /// Offending head or short reason.
        detail: String,
    },
    /// Malformed payload (wrong arity, bad handle, unknown attr, …).
    Malformed {
        /// Short reason.
        detail: String,
    },
}

impl std::fmt::Display for ExprCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidForm => f.write_str("invalid AIR expression form"),
            Self::UnsupportedExpr { detail } => {
                write!(f, "unsupported AIR expression: {detail}")
            }
            Self::Malformed { detail } => write!(f, "malformed AIR expression: {detail}"),
        }
    }
}

impl std::error::Error for ExprCodecError {}

fn malformed(detail: impl Into<String>) -> ExprCodecError {
    ExprCodecError::Malformed {
        detail: detail.into(),
    }
}

fn unsupported(detail: impl Into<String>) -> ExprCodecError {
    ExprCodecError::UnsupportedExpr {
        detail: detail.into(),
    }
}

/// Encode one admitted scalar / aggregate / call / tensor expression.
///
/// # Errors
/// Returns [`ExprCodecError::UnsupportedExpr`] for nested control-flow forms
/// owned by the functions codec, or [`ExprCodecError::Malformed`] when a live
/// payload cannot be projected (for example an invalid permutation or
/// materialize width).
pub fn encode_expr(expr: &AirExpr, interner: &Interner) -> Result<Sexp, ExprCodecError> {
    Ok(match expr {
        AirExpr::Copy(value) => Sexp::List(vec![Sexp::Symbol("copy".into()), encode_value(*value)]),
        AirExpr::Unit => list1("unit"),
        AirExpr::Literal(literal) => Sexp::List(vec![
            Sexp::Symbol("literal".into()),
            encode_literal(literal, interner)?,
        ]),
        AirExpr::Unary { op, operand } => Sexp::List(vec![
            Sexp::Symbol("unary".into()),
            Sexp::Symbol(un_op_word(*op).into()),
            encode_value(*operand),
        ]),
        AirExpr::Binary { op, lhs, rhs } => Sexp::List(vec![
            Sexp::Symbol("binary".into()),
            Sexp::Symbol(bin_op_word(*op).into()),
            encode_value(*lhs),
            encode_value(*rhs),
        ]),
        AirExpr::Field { object, field } => Sexp::List(vec![
            Sexp::Symbol("field-proj".into()),
            encode_value(*object),
            encode_field_key(*field, interner),
        ]),
        AirExpr::Index { object, index } => Sexp::List(vec![
            Sexp::Symbol("index".into()),
            encode_value(*object),
            encode_value(*index),
        ]),
        AirExpr::Range { start, end, step } => {
            let mut parts = vec![
                Sexp::Symbol("range".into()),
                encode_value(*start),
                encode_value(*end),
            ];
            if let Some(step) = step {
                parts.push(encode_value(*step));
            }
            Sexp::List(parts)
        }
        AirExpr::Materialize { width, value } => Sexp::List(vec![
            Sexp::Symbol("materialize".into()),
            encode_materialize_width(*width)?,
            encode_value(*value),
        ]),
        AirExpr::Array(values) => {
            let mut parts = vec![Sexp::Symbol("array".into())];
            parts.extend(values.iter().map(|v| encode_value(*v)));
            Sexp::List(parts)
        }
        AirExpr::Tuple(values) => {
            let mut parts = vec![Sexp::Symbol("tuple".into())];
            parts.extend(values.iter().map(|v| encode_value(*v)));
            Sexp::List(parts)
        }
        AirExpr::Record { fields } => Sexp::List(vec![
            Sexp::Symbol("record".into()),
            encode_struct_fields(fields, interner)?,
        ]),
        AirExpr::Struct { def_id, fields } => Sexp::List(vec![
            Sexp::Symbol("struct".into()),
            encode_def(*def_id),
            encode_struct_fields(fields, interner)?,
        ]),
        AirExpr::Call { callee, args } => {
            let mut parts = vec![Sexp::Symbol("call".into()), encode_def(*callee)];
            parts.extend(args.iter().map(|v| encode_value(*v)));
            Sexp::List(parts)
        }
        AirExpr::TensorOp { op, args } => encode_tensor(*op, args)?,
        AirExpr::ScaledContraction { contract, args } => {
            encode_scaled_contraction(contract, args, interner)?
        }
        AirExpr::RoutedContraction { contract, args } => {
            encode_routed_contraction(contract, args, interner)?
        }
        AirExpr::ShapeSize { shape, axis } => encode_shape_size(*shape, *axis),
        AirExpr::Block(_) | AirExpr::If { .. } | AirExpr::Match { .. } => {
            return Err(unsupported(
                "nested control-flow expressions belong to the functions codec slice",
            ));
        }
    })
}

/// Decode one admitted scalar / aggregate / call / tensor expression.
///
/// # Errors
/// Rejects unknown heads, wrong arity, invalid handles, unknown ops or
/// literal atoms, invalid materialize widths, unknown tensor ops or
/// attributes, and malformed contraction metadata.
pub fn decode_expr(value: &Sexp, interner: &mut Interner) -> Result<AirExpr, ExprCodecError> {
    let Sexp::List(parts) = value else {
        return Err(ExprCodecError::InvalidForm);
    };
    let Some(Sexp::Symbol(head)) = parts.first() else {
        return Err(ExprCodecError::InvalidForm);
    };
    match head.as_str() {
        "copy" => match parts.as_slice() {
            [_, value] => Ok(AirExpr::Copy(decode_value(value)?)),
            _ => Err(malformed("copy expects one value")),
        },
        "unit" => match parts.as_slice() {
            [_] => Ok(AirExpr::Unit),
            _ => Err(malformed("unit takes no operands")),
        },
        "literal" => match parts.as_slice() {
            [_, atom] => Ok(AirExpr::Literal(decode_literal(atom, interner)?)),
            _ => Err(malformed("literal expects one atom")),
        },
        "unary" => match parts.as_slice() {
            [_, op, operand] => Ok(AirExpr::Unary {
                op: decode_un_op(op)?,
                operand: decode_value(operand)?,
            }),
            _ => Err(malformed("unary expects OP and one value")),
        },
        "binary" => match parts.as_slice() {
            [_, op, lhs, rhs] => Ok(AirExpr::Binary {
                op: decode_bin_op(op)?,
                lhs: decode_value(lhs)?,
                rhs: decode_value(rhs)?,
            }),
            _ => Err(malformed("binary expects OP and two values")),
        },
        "field-proj" => match parts.as_slice() {
            [_, object, field] => Ok(AirExpr::Field {
                object: decode_value(object)?,
                field: decode_field_key(field, interner)?,
            }),
            _ => Err(malformed("field-proj expects a value and a field key")),
        },
        "index" => match parts.as_slice() {
            [_, object, index] => Ok(AirExpr::Index {
                object: decode_value(object)?,
                index: decode_value(index)?,
            }),
            _ => Err(malformed("index expects object and index values")),
        },
        "range" => match parts.as_slice() {
            [_, start, end] => Ok(AirExpr::Range {
                start: decode_value(start)?,
                end: decode_value(end)?,
                step: None,
            }),
            [_, start, end, step] => Ok(AirExpr::Range {
                start: decode_value(start)?,
                end: decode_value(end)?,
                step: Some(decode_value(step)?),
            }),
            _ => Err(malformed("range expects two or three values")),
        },
        "materialize" => match parts.as_slice() {
            [_, width, value] => Ok(AirExpr::Materialize {
                width: decode_materialize_width(width)?,
                value: decode_value(value)?,
            }),
            _ => Err(malformed("materialize expects WIDTH and one value")),
        },
        "array" => Ok(AirExpr::Array(
            parts[1..]
                .iter()
                .map(decode_value)
                .collect::<Result<_, _>>()?,
        )),
        "tuple" => Ok(AirExpr::Tuple(
            parts[1..]
                .iter()
                .map(decode_value)
                .collect::<Result<_, _>>()?,
        )),
        "record" => match parts.as_slice() {
            [_, fields] => Ok(AirExpr::Record {
                fields: decode_struct_fields(fields, interner)?,
            }),
            _ => Err(malformed("record expects a field list")),
        },
        "struct" => match parts.as_slice() {
            [_, def, fields] => Ok(AirExpr::Struct {
                def_id: decode_def(def)?,
                fields: decode_struct_fields(fields, interner)?,
            }),
            _ => Err(malformed("struct expects (def D) and a field list")),
        },
        "call" => {
            if parts.len() < 2 {
                return Err(malformed("call expects (def D) and zero or more values"));
            }
            Ok(AirExpr::Call {
                callee: decode_def(&parts[1])?,
                args: parts[2..]
                    .iter()
                    .map(decode_value)
                    .collect::<Result<_, _>>()?,
            })
        }
        "tensor" => decode_tensor(parts),
        "scaled-contraction" => decode_scaled_contraction(parts, interner),
        "routed-contraction" => decode_routed_contraction(parts, interner),
        "shape-size" => decode_shape_size(parts),
        "block" | "if" | "match" => Err(unsupported(
            "nested control-flow expressions belong to the functions codec slice",
        )),
        other => Err(unsupported(format!("unknown expression head {other}"))),
    }
}

/// Encode one schema-1 literal atom (without the outer `(literal …)` wrapper).
///
/// Used by the functions-section pattern codec for `(pattern-literal LIT)`.
///
/// # Errors
/// Returns [`ExprCodecError::Malformed`] for invalid exact-decimal text.
pub(crate) fn encode_literal(
    literal: &AirLiteral,
    interner: &Interner,
) -> Result<Sexp, ExprCodecError> {
    Ok(match literal {
        AirLiteral::Int(n) => Sexp::List(vec![Sexp::Symbol("int".into()), encode_i64(*n)]),
        AirLiteral::Float(n) => Sexp::List(vec![
            Sexp::Symbol("float".into()),
            encode_float_bits(n.to_bits()),
        ]),
        AirLiteral::ExactDec(text) => {
            let spelling = interner.resolve(*text);
            validate_exact_dec(spelling)?;
            Sexp::List(vec![
                Sexp::Symbol("exact_dec".into()),
                Sexp::Str(spelling.to_owned()),
            ])
        }
        AirLiteral::SymConst(symbol) => Sexp::List(vec![
            Sexp::Symbol("sym_const".into()),
            Sexp::Symbol(symbol.name().into()),
        ]),
        AirLiteral::String(text) => Sexp::List(vec![
            Sexp::Symbol("string".into()),
            Sexp::Str(interner.resolve(*text).to_owned()),
        ]),
        AirLiteral::Ascii(text) => Sexp::List(vec![
            Sexp::Symbol("ascii".into()),
            Sexp::Str(interner.resolve(*text).to_owned()),
        ]),
        AirLiteral::Bytes(text) => Sexp::List(vec![
            Sexp::Symbol("bytes".into()),
            Sexp::Str(interner.resolve(*text).to_owned()),
        ]),
        AirLiteral::Regex { pattern, flags } => {
            let mut parts = vec![
                Sexp::Symbol("regex".into()),
                Sexp::Str(interner.resolve(*pattern).to_owned()),
            ];
            if let Some(flags) = flags {
                parts.push(Sexp::List(vec![
                    Sexp::Symbol("flags".into()),
                    Sexp::Str(interner.resolve(*flags).to_owned()),
                ]));
            }
            Sexp::List(parts)
        }
        AirLiteral::Bool(true) => Sexp::List(vec![
            Sexp::Symbol("bool".into()),
            Sexp::Symbol("true".into()),
        ]),
        AirLiteral::Bool(false) => Sexp::List(vec![
            Sexp::Symbol("bool".into()),
            Sexp::Symbol("false".into()),
        ]),
        AirLiteral::Nil => list1("nil"),
    })
}

/// Decode one schema-1 literal atom (without the outer `(literal …)` wrapper).
///
/// # Errors
/// Rejects unknown literal heads and malformed payloads.
pub(crate) fn decode_literal(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<AirLiteral, ExprCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("literal atom must be a list"));
    };
    let Some(Sexp::Symbol(head)) = parts.first() else {
        return Err(malformed("literal atom must be headed by a symbol"));
    };
    match head.as_str() {
        "int" => match parts.as_slice() {
            [_, atom] => Ok(AirLiteral::Int(decode_i64(atom)?)),
            _ => Err(malformed("signed expects one integer")),
        },
        "float" => match parts.as_slice() {
            [_, bits] => Ok(AirLiteral::Float(f64::from_bits(decode_float_bits(bits)?))),
            _ => Err(malformed("float expects (bits #x…)")),
        },
        "exact_dec" => match parts.as_slice() {
            [_, Sexp::Str(text)] => {
                validate_exact_dec(text)?;
                Ok(AirLiteral::ExactDec(interner.intern(text)))
            }
            _ => Err(malformed("exact_dec expects one string")),
        },
        "sym_const" => match parts.as_slice() {
            [_, Sexp::Symbol(name)] => {
                let symbol = AirSymConst::from_name(name)
                    .ok_or_else(|| malformed(format!("unknown sym_const {name}")))?;
                Ok(AirLiteral::SymConst(symbol))
            }
            _ => Err(malformed("sym_const expects one symbol name")),
        },
        "string" => match parts.as_slice() {
            [_, Sexp::Str(text)] => Ok(AirLiteral::String(interner.intern(text))),
            _ => Err(malformed("string expects one string")),
        },
        "ascii" => match parts.as_slice() {
            [_, Sexp::Str(text)] => Ok(AirLiteral::Ascii(interner.intern(text))),
            _ => Err(malformed("ascii expects one string")),
        },
        "bytes" => match parts.as_slice() {
            [_, Sexp::Str(text)] => Ok(AirLiteral::Bytes(interner.intern(text))),
            _ => Err(malformed("bytes expects one string")),
        },
        "regex" => match parts.as_slice() {
            [_, Sexp::Str(pattern)] => Ok(AirLiteral::Regex {
                pattern: interner.intern(pattern),
                flags: None,
            }),
            [_, Sexp::Str(pattern), flags] => Ok(AirLiteral::Regex {
                pattern: interner.intern(pattern),
                flags: Some(decode_regex_flags(flags, interner)?),
            }),
            _ => Err(malformed("regex expects a pattern and optional flags")),
        },
        "bool" => match parts.as_slice() {
            [_, Sexp::Symbol(word)] if word == "true" => Ok(AirLiteral::Bool(true)),
            [_, Sexp::Symbol(word)] if word == "false" => Ok(AirLiteral::Bool(false)),
            _ => Err(malformed("bool expects true or false")),
        },
        "nil" => match parts.as_slice() {
            [_] => Ok(AirLiteral::Nil),
            _ => Err(malformed("nil takes no operands")),
        },
        other => Err(unsupported(format!("unknown literal head {other}"))),
    }
}

fn decode_regex_flags(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<radix_lexer::Symbol, ExprCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("regex flags must be a named field"));
    };
    match parts.as_slice() {
        [Sexp::Symbol(tag), Sexp::Str(flags)] if tag == "flags" => Ok(interner.intern(flags)),
        _ => Err(malformed("regex flags expects (flags \"…\")")),
    }
}

fn encode_field_key(field: AirFieldKey, interner: &Interner) -> Sexp {
    match field {
        AirFieldKey::Name(name) => Sexp::List(vec![
            Sexp::Symbol("field".into()),
            Sexp::Str(interner.resolve(name).to_owned()),
        ]),
        AirFieldKey::Position(index) => Sexp::List(vec![
            Sexp::Symbol("field-index".into()),
            Sexp::Uint(u64::from(index)),
        ]),
    }
}

fn decode_field_key(value: &Sexp, interner: &mut Interner) -> Result<AirFieldKey, ExprCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("field key must be a list"));
    };
    match parts.as_slice() {
        [Sexp::Symbol(tag), Sexp::Str(name)] if tag == "field" => {
            Ok(AirFieldKey::Name(interner.intern(name)))
        }
        [Sexp::Symbol(tag), atom] if tag == "field-index" => {
            let index = decode_u32_atom(std::slice::from_ref(atom))?;
            Ok(AirFieldKey::Position(index))
        }
        _ => Err(malformed(
            "field key expects (field \"…\") or (field-index K)",
        )),
    }
}

fn encode_materialize_width(width: NumericWidth) -> Result<Sexp, ExprCodecError> {
    if !(width.is_float() || width.is_decimal()) {
        return Err(malformed(
            "materialize width must be a float or decimal storage width",
        ));
    }
    let Some(marker) = width.shorthand_marker() else {
        return Err(unsupported(format!(
            "materialize width {} has no schema-1 shorthand marker",
            width.faber_marker()
        )));
    };
    Ok(Sexp::Symbol(marker.into()))
}

fn decode_materialize_width(value: &Sexp) -> Result<NumericWidth, ExprCodecError> {
    let Sexp::Symbol(marker) = value else {
        return Err(malformed("materialize width must be a marker symbol"));
    };
    if marker == "inf" {
        return Err(unsupported("unbounded integer width inf"));
    }
    // Match the types-table marker order: Int first (admits `d64`), then Float.
    let width = NumericWidth::from_marker(marker, Primitive::Int)
        .or_else(|_| NumericWidth::from_marker(marker, Primitive::Float))
        .map_err(|_| malformed(format!("unknown materialize width {marker}")))?;
    if !(width.is_float() || width.is_decimal()) {
        return Err(malformed(
            "materialize width must be a float or decimal storage width",
        ));
    }
    Ok(width)
}

fn encode_float_bits(bits: u64) -> Sexp {
    Sexp::List(vec![
        Sexp::Symbol("bits".into()),
        // Handroll refuses bare `#…` atoms; the symbol content is still `#x` +
        // 16 uppercase hex digits and prints bar-quoted.
        Sexp::Symbol(format!("#x{bits:016X}")),
    ])
}

fn decode_float_bits(value: &Sexp) -> Result<u64, ExprCodecError> {
    match value {
        Sexp::List(parts) => match parts.as_slice() {
            [Sexp::Symbol(tag), Sexp::Symbol(hex)] if tag == "bits" => decode_bits_hex(hex),
            _ => Err(malformed("float bits must be (bits #x…)")),
        },
        Sexp::Float(_) => Err(malformed(
            "bare float tokens are not AirLiteral::Float identity",
        )),
        _ => Err(malformed("float expects (bits #x…)")),
    }
}

fn decode_bits_hex(text: &str) -> Result<u64, ExprCodecError> {
    let Some(digits) = text.strip_prefix("#x") else {
        return Err(malformed("bits payload must start with #x"));
    };
    if digits.len() != 16 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(malformed(
            "bits payload must be 16 hexadecimal digits after #x",
        ));
    }
    if digits.bytes().any(|b| b.is_ascii_lowercase()) {
        return Err(malformed("bits hex digits must be uppercase"));
    }
    u64::from_str_radix(digits, 16).map_err(|_| malformed("invalid bits hex"))
}

fn encode_i64(value: i64) -> Sexp {
    if value >= 0 {
        Sexp::Uint(value as u64)
    } else {
        Sexp::Int(i128::from(value))
    }
}

fn decode_i64(value: &Sexp) -> Result<i64, ExprCodecError> {
    match value {
        Sexp::Int(n) => i64::try_from(*n).map_err(|_| malformed("signed out of i64 range")),
        Sexp::Uint(n) => i64::try_from(*n).map_err(|_| malformed("signed out of i64 range")),
        _ => Err(malformed("expected integer atom")),
    }
}

fn validate_exact_dec(text: &str) -> Result<(), ExprCodecError> {
    // Schema-1 exact_dec: optional '-', digits, optional '.' fraction, optional
    // [eE][+-]?digits. No '_' separators and no hex/binary prefixes.
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return Err(malformed("exact_dec text must not be empty"));
    }
    let mut i = 0usize;
    if bytes[i] == b'-' {
        i += 1;
        if i == bytes.len() {
            return Err(malformed("exact_dec needs digits after '-'"));
        }
    }
    let start_digits = i;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i == start_digits {
        return Err(malformed("exact_dec needs a digit mantissa"));
    }
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == frac_start {
            return Err(malformed("exact_dec needs digits after '.'"));
        }
    }
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            return Err(malformed("exact_dec needs digits in the exponent"));
        }
    }
    if i != bytes.len() {
        return Err(malformed("exact_dec text outside the v1 decimal grammar"));
    }
    Ok(())
}

fn un_op_word(op: AirUnOp) -> &'static str {
    match op {
        AirUnOp::Tanh => "tanh",
        AirUnOp::Neg => "neg",
        AirUnOp::Not => "not",
        AirUnOp::BitNot => "bit-not",
    }
}

fn decode_un_op(value: &Sexp) -> Result<AirUnOp, ExprCodecError> {
    match value {
        Sexp::Symbol(word) => match word.as_str() {
            "tanh" => Ok(AirUnOp::Tanh),
            "neg" => Ok(AirUnOp::Neg),
            "not" => Ok(AirUnOp::Not),
            "bit-not" => Ok(AirUnOp::BitNot),
            other => Err(malformed(format!("unknown unary op {other}"))),
        },
        _ => Err(malformed("unary op must be a symbol")),
    }
}

fn bin_op_word(op: AirBinOp) -> &'static str {
    match op {
        AirBinOp::Add => "add",
        AirBinOp::Sub => "sub",
        AirBinOp::Mul => "mul",
        AirBinOp::Div => "div",
        AirBinOp::Mod => "mod",
        AirBinOp::Eq => "eq",
        AirBinOp::NotEq => "not-eq",
        AirBinOp::ApproxEq => "approx-eq",
        AirBinOp::ApproxNotEq => "approx-not-eq",
        AirBinOp::FuzzyEq => "fuzzy-eq",
        AirBinOp::FuzzyNotEq => "fuzzy-not-eq",
        AirBinOp::StrictEq => "strict-eq",
        AirBinOp::StrictNotEq => "strict-not-eq",
        AirBinOp::Lt => "lt",
        AirBinOp::Gt => "gt",
        AirBinOp::LtEq => "lt-eq",
        AirBinOp::GtEq => "gt-eq",
        AirBinOp::And => "and",
        AirBinOp::Or => "or",
        AirBinOp::Coalesce => "coalesce",
        AirBinOp::BitAnd => "bit-and",
        AirBinOp::BitOr => "bit-or",
        AirBinOp::BitXor => "bit-xor",
        AirBinOp::Shl => "shl",
        AirBinOp::Shr => "shr",
        AirBinOp::Is => "is",
        AirBinOp::IsNot => "is-not",
        AirBinOp::InRange => "in-range",
        AirBinOp::Between => "between",
        AirBinOp::NotInRange => "not-in-range",
        AirBinOp::NotBetween => "not-between",
    }
}

fn decode_bin_op(value: &Sexp) -> Result<AirBinOp, ExprCodecError> {
    match value {
        Sexp::Symbol(word) => match word.as_str() {
            "add" => Ok(AirBinOp::Add),
            "sub" => Ok(AirBinOp::Sub),
            "mul" => Ok(AirBinOp::Mul),
            "div" => Ok(AirBinOp::Div),
            "mod" => Ok(AirBinOp::Mod),
            "eq" => Ok(AirBinOp::Eq),
            "not-eq" => Ok(AirBinOp::NotEq),
            "approx-eq" => Ok(AirBinOp::ApproxEq),
            "approx-not-eq" => Ok(AirBinOp::ApproxNotEq),
            "fuzzy-eq" => Ok(AirBinOp::FuzzyEq),
            "fuzzy-not-eq" => Ok(AirBinOp::FuzzyNotEq),
            "strict-eq" => Ok(AirBinOp::StrictEq),
            "strict-not-eq" => Ok(AirBinOp::StrictNotEq),
            "lt" => Ok(AirBinOp::Lt),
            "gt" => Ok(AirBinOp::Gt),
            "lt-eq" => Ok(AirBinOp::LtEq),
            "gt-eq" => Ok(AirBinOp::GtEq),
            "and" => Ok(AirBinOp::And),
            "or" => Ok(AirBinOp::Or),
            "coalesce" => Ok(AirBinOp::Coalesce),
            "bit-and" => Ok(AirBinOp::BitAnd),
            "bit-or" => Ok(AirBinOp::BitOr),
            "bit-xor" => Ok(AirBinOp::BitXor),
            "shl" => Ok(AirBinOp::Shl),
            "shr" => Ok(AirBinOp::Shr),
            "is" => Ok(AirBinOp::Is),
            "is-not" => Ok(AirBinOp::IsNot),
            "in-range" => Ok(AirBinOp::InRange),
            "between" => Ok(AirBinOp::Between),
            "not-in-range" => Ok(AirBinOp::NotInRange),
            "not-between" => Ok(AirBinOp::NotBetween),
            other => Err(malformed(format!("unknown binary op {other}"))),
        },
        _ => Err(malformed("binary op must be a symbol")),
    }
}

fn encode_struct_fields(
    fields: &[AirStructField],
    interner: &Interner,
) -> Result<Sexp, ExprCodecError> {
    let mut out = Vec::with_capacity(fields.len());
    for field in fields {
        out.push(Sexp::List(vec![
            Sexp::Str(interner.resolve(field.name).to_owned()),
            encode_value(field.value),
        ]));
    }
    Ok(Sexp::List(out))
}

fn decode_struct_fields(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<Vec<AirStructField>, ExprCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("struct/record fields must be a list"));
    };
    parts
        .iter()
        .map(|entry| {
            let Sexp::List(pair) = entry else {
                return Err(malformed("field pair must be a list"));
            };
            match pair.as_slice() {
                [Sexp::Str(name), value] => Ok(AirStructField {
                    name: interner.intern(name),
                    value: decode_value(value)?,
                }),
                _ => Err(malformed("field pair expects (\"name\" vN)")),
            }
        })
        .collect()
}

/// Fixed operand count for a schema-1 [`AirTensorOp`] derived from live AIR
/// conventions, or `None` for variable-arity ops (`concat`, `slice-axis`,
/// `reshape`, `cross-entropy-integer`, `cross-entropy-integer-vjp`).
pub(crate) fn tensor_op_fixed_arity(op: AirTensorOp) -> Option<usize> {
    match op {
        AirTensorOp::Cast
        | AirTensorOp::Neg
        | AirTensorOp::Abs
        | AirTensorOp::Round
        | AirTensorOp::Sum
        | AirTensorOp::Mean
        | AirTensorOp::Max
        | AirTensorOp::Min
        | AirTensorOp::Transpose
        | AirTensorOp::Permute(_)
        | AirTensorOp::Exp
        | AirTensorOp::Log
        | AirTensorOp::Relu
        | AirTensorOp::Sqrt
        | AirTensorOp::Gelu
        | AirTensorOp::Tanh
        | AirTensorOp::Softmax
        | AirTensorOp::LogSumExp { .. }
        | AirTensorOp::SumAxis { .. }
        | AirTensorOp::Not
        | AirTensorOp::Detach => Some(1),

        AirTensorOp::Add
        | AirTensorOp::Sub
        | AirTensorOp::Mul
        | AirTensorOp::Div
        | AirTensorOp::MatMul
        | AirTensorOp::Fill
        | AirTensorOp::Expand
        | AirTensorOp::LogSumExpVjp { .. }
        | AirTensorOp::CrossEntropy
        | AirTensorOp::Rope { .. }
        | AirTensorOp::Lt
        | AirTensorOp::Gt
        | AirTensorOp::LtEq
        | AirTensorOp::GtEq
        | AirTensorOp::Eq
        | AirTensorOp::NotEq
        | AirTensorOp::And
        | AirTensorOp::Or
        | AirTensorOp::Gather
        | AirTensorOp::ScatterAdd
        | AirTensorOp::IndexedGather { .. }
        | AirTensorOp::Scan { .. } => Some(2),

        AirTensorOp::Select | AirTensorOp::IndexedScatter { .. } => Some(3),

        AirTensorOp::BatchedAttention { .. } => Some(4),

        AirTensorOp::LayerNorm {
            has_gamma,
            has_beta,
            ..
        } => Some(1 + usize::from(has_gamma) + usize::from(has_beta)),
        AirTensorOp::RmsNorm { epsilon_bits, .. } => {
            Some(if epsilon_bits.is_some() { 2 } else { 3 })
        }

        AirTensorOp::Concat { .. }
        | AirTensorOp::SliceAxis { .. }
        | AirTensorOp::Reshape
        | AirTensorOp::CrossEntropyInteger
        | AirTensorOp::CrossEntropyIntegerVjp => None,
    }
}

/// Reject fixed-arity tensor ops whose operand count disagrees with live AIR.
/// Variable-arity forms are left alone.
///
/// # Errors
/// Returns [`ExprCodecError::Malformed`] when `op` has a fixed operand count
/// that does not equal `arg_count`.
pub(crate) fn validate_tensor_op_arity(
    op: AirTensorOp,
    arg_count: usize,
) -> Result<(), ExprCodecError> {
    if let Some(expected) = tensor_op_fixed_arity(op)
        && arg_count != expected
    {
        return Err(malformed(format!(
            "tensor `{}` expects {expected} value args, found {arg_count}",
            tensor_op_wire_name(op),
        )));
    }
    Ok(())
}

fn tensor_op_wire_name(op: AirTensorOp) -> &'static str {
    match op {
        AirTensorOp::Cast => "cast",
        AirTensorOp::Add => "add",
        AirTensorOp::Sub => "sub",
        AirTensorOp::Mul => "mul",
        AirTensorOp::Div => "div",
        AirTensorOp::Neg => "neg",
        AirTensorOp::Abs => "abs",
        AirTensorOp::Round => "round",
        AirTensorOp::Sum => "sum",
        AirTensorOp::Mean => "mean",
        AirTensorOp::Max => "max",
        AirTensorOp::Min => "min",
        AirTensorOp::MatMul => "matmul",
        AirTensorOp::Transpose => "transpose",
        AirTensorOp::Permute(_) => "permute",
        AirTensorOp::Concat { .. } => "concat",
        AirTensorOp::SliceAxis { .. } => "slice-axis",
        AirTensorOp::Fill => "fill",
        AirTensorOp::Expand => "expand",
        AirTensorOp::Reshape => "reshape",
        AirTensorOp::Exp => "exp",
        AirTensorOp::Log => "log",
        AirTensorOp::Relu => "relu",
        AirTensorOp::Sqrt => "sqrt",
        AirTensorOp::Gelu => "gelu",
        AirTensorOp::Tanh => "tanh",
        AirTensorOp::Softmax => "softmax",
        AirTensorOp::LogSumExp { .. } => "log-sum-exp",
        AirTensorOp::LogSumExpVjp { .. } => "log-sum-exp-vjp",
        AirTensorOp::LayerNorm { .. } => "layer-norm",
        AirTensorOp::SumAxis { .. } => "sum-axis",
        AirTensorOp::CrossEntropy => "cross-entropy",
        AirTensorOp::CrossEntropyInteger => "cross-entropy-integer",
        AirTensorOp::CrossEntropyIntegerVjp => "cross-entropy-integer-vjp",
        AirTensorOp::RmsNorm { .. } => "rms-norm",
        AirTensorOp::Rope { .. } => "rope",
        AirTensorOp::BatchedAttention { .. } => "batched-attention",
        AirTensorOp::Lt => "lt",
        AirTensorOp::Gt => "gt",
        AirTensorOp::LtEq => "lt-eq",
        AirTensorOp::GtEq => "gt-eq",
        AirTensorOp::Eq => "eq",
        AirTensorOp::NotEq => "not-eq",
        AirTensorOp::And => "and",
        AirTensorOp::Or => "or",
        AirTensorOp::Not => "not",
        AirTensorOp::Select => "select",
        AirTensorOp::Gather => "gather",
        AirTensorOp::ScatterAdd => "scatter-add",
        AirTensorOp::IndexedGather { .. } => "indexed-gather",
        AirTensorOp::IndexedScatter { .. } => "indexed-scatter",
        AirTensorOp::Scan { .. } => "scan",
        AirTensorOp::Detach => "detach",
    }
}

fn encode_tensor(op: AirTensorOp, args: &[AirValueId]) -> Result<Sexp, ExprCodecError> {
    validate_tensor_op_arity(op, args.len())?;
    let op_sym = tensor_op_wire_name(op);
    let attrs = encode_tensor_attrs(op)?;
    let mut parts = Vec::with_capacity(2 + args.len() + attrs.len());
    parts.push(Sexp::Symbol("tensor".into()));
    parts.push(Sexp::Symbol(op_sym.into()));
    parts.extend(args.iter().copied().map(encode_value));
    parts.extend(attrs);
    Ok(Sexp::List(parts))
}

fn decode_tensor(parts: &[Sexp]) -> Result<AirExpr, ExprCodecError> {
    if parts.len() < 2 {
        return Err(malformed("tensor expects OP and optional args/attrs"));
    }
    let Sexp::Symbol(op_sym) = &parts[1] else {
        return Err(malformed("tensor op must be a symbol"));
    };
    let mut args = Vec::new();
    let mut attrs = Vec::new();
    let mut seen_attr = false;
    for item in &parts[2..] {
        if let Ok(value) = decode_value(item) {
            if seen_attr {
                return Err(malformed("tensor value args must precede attributes"));
            }
            args.push(value);
            continue;
        }
        seen_attr = true;
        attrs.push(item.clone());
    }
    let op = decode_tensor_op(op_sym, &attrs)?;
    validate_tensor_op_arity(op, args.len())?;
    Ok(AirExpr::TensorOp { op, args })
}

fn encode_tensor_attrs(op: AirTensorOp) -> Result<Vec<Sexp>, ExprCodecError> {
    Ok(match op {
        AirTensorOp::Permute(perm) => vec![named_uints(
            "axes",
            perm.as_slice().iter().map(|a| u64::from(*a)),
        )],
        AirTensorOp::Concat { axis } => vec![named_usize("axis", axis)?],
        AirTensorOp::SliceAxis { axis, index } => {
            vec![named_usize("axis", axis)?, named_usize("index", index)?]
        }
        AirTensorOp::LogSumExp { axis }
        | AirTensorOp::LogSumExpVjp { axis }
        | AirTensorOp::SumAxis { axis } => vec![named_i64("axis", axis)],
        AirTensorOp::LayerNorm {
            axis,
            epsilon_bits,
            has_gamma,
            has_beta,
        } => vec![
            named_i64("axis", axis),
            named_u64("epsilon-bits", epsilon_bits),
            named_bool("gamma", has_gamma),
            named_bool("beta", has_beta),
        ],
        AirTensorOp::RmsNorm { axis, epsilon_bits } => {
            let mut attrs = vec![named_i64("axis", axis)];
            match epsilon_bits {
                Some(bits) => attrs.push(named_u64("epsilon-bits", bits)),
                None => attrs.push(list1("epsilon-operand")),
            }
            attrs
        }
        AirTensorOp::Rope { pos, dim } => {
            vec![named_i64("pos", pos), named_i64("dim", dim)]
        }
        AirTensorOp::BatchedAttention {
            policy,
            kv_heads,
            q_per_kv,
            seq,
            head_dim,
            hidden,
        } => vec![
            named_symbol("policy", attention_policy_word(policy)),
            named_i64("kv-heads", kv_heads),
            named_i64("q-per-kv", q_per_kv),
            named_i64("seq", seq),
            named_i64("head-dim", head_dim),
            named_i64("hidden", hidden),
        ],
        AirTensorOp::IndexedGather { axis } => vec![named_u32("axis", axis)],
        AirTensorOp::IndexedScatter { axis, policy } => vec![
            named_u32("axis", axis),
            named_symbol("policy", scatter_policy_word(policy)),
        ],
        AirTensorOp::Scan { combine } => vec![Sexp::List(vec![
            Sexp::Symbol("combine".into()),
            encode_def(combine),
        ])],
        AirTensorOp::Cast
        | AirTensorOp::Add
        | AirTensorOp::Sub
        | AirTensorOp::Mul
        | AirTensorOp::Div
        | AirTensorOp::Neg
        | AirTensorOp::Abs
        | AirTensorOp::Round
        | AirTensorOp::Sum
        | AirTensorOp::Mean
        | AirTensorOp::Max
        | AirTensorOp::Min
        | AirTensorOp::MatMul
        | AirTensorOp::Transpose
        | AirTensorOp::Fill
        | AirTensorOp::Expand
        | AirTensorOp::Reshape
        | AirTensorOp::Exp
        | AirTensorOp::Log
        | AirTensorOp::Relu
        | AirTensorOp::Sqrt
        | AirTensorOp::Gelu
        | AirTensorOp::Tanh
        | AirTensorOp::Softmax
        | AirTensorOp::CrossEntropy
        | AirTensorOp::CrossEntropyInteger
        | AirTensorOp::CrossEntropyIntegerVjp
        | AirTensorOp::Lt
        | AirTensorOp::Gt
        | AirTensorOp::LtEq
        | AirTensorOp::GtEq
        | AirTensorOp::Eq
        | AirTensorOp::NotEq
        | AirTensorOp::And
        | AirTensorOp::Or
        | AirTensorOp::Not
        | AirTensorOp::Select
        | AirTensorOp::Gather
        | AirTensorOp::ScatterAdd
        | AirTensorOp::Detach => vec![],
    })
}

fn decode_tensor_op(op_sym: &str, attrs: &[Sexp]) -> Result<AirTensorOp, ExprCodecError> {
    match op_sym {
        "cast" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Cast),
        "add" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Add),
        "sub" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Sub),
        "mul" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Mul),
        "div" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Div),
        "neg" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Neg),
        "abs" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Abs),
        "round" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Round),
        "sum" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Sum),
        "mean" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Mean),
        "max" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Max),
        "min" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Min),
        "matmul" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::MatMul),
        "transpose" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Transpose),
        "permute" => {
            let matched = match_attrs(attrs, &["axes"])?;
            let axes = decode_u8_list(matched[0])?;
            let perm = AirPermutation::new(&axes).ok_or_else(|| {
                malformed("permute axes must be a nonempty bijection of length ≤ 255")
            })?;
            Ok(AirTensorOp::Permute(perm))
        }
        "concat" => {
            let matched = match_attrs(attrs, &["axis"])?;
            Ok(AirTensorOp::Concat {
                axis: decode_usize_atom(matched[0])?,
            })
        }
        "slice-axis" => {
            let matched = match_attrs(attrs, &["axis", "index"])?;
            Ok(AirTensorOp::SliceAxis {
                axis: decode_usize_atom(matched[0])?,
                index: decode_usize_atom(matched[1])?,
            })
        }
        "fill" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Fill),
        "expand" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Expand),
        "reshape" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Reshape),
        "exp" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Exp),
        "log" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Log),
        "relu" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Relu),
        "sqrt" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Sqrt),
        "gelu" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Gelu),
        "tanh" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Tanh),
        "softmax" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Softmax),
        "log-sum-exp" => {
            let matched = match_attrs(attrs, &["axis"])?;
            Ok(AirTensorOp::LogSumExp {
                axis: decode_i64_atom(matched[0])?,
            })
        }
        "log-sum-exp-vjp" => {
            let matched = match_attrs(attrs, &["axis"])?;
            Ok(AirTensorOp::LogSumExpVjp {
                axis: decode_i64_atom(matched[0])?,
            })
        }
        "layer-norm" => {
            let matched = match_attrs(attrs, &["axis", "epsilon-bits", "gamma", "beta"])?;
            Ok(AirTensorOp::LayerNorm {
                axis: decode_i64_atom(matched[0])?,
                epsilon_bits: decode_u64_atom(matched[1])?,
                has_gamma: decode_bool_atom(matched[2])?,
                has_beta: decode_bool_atom(matched[3])?,
            })
        }
        "sum-axis" => {
            let matched = match_attrs(attrs, &["axis"])?;
            Ok(AirTensorOp::SumAxis {
                axis: decode_i64_atom(matched[0])?,
            })
        }
        "cross-entropy" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::CrossEntropy),
        "cross-entropy-integer" => {
            expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::CrossEntropyInteger)
        }
        "cross-entropy-integer-vjp" => {
            expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::CrossEntropyIntegerVjp)
        }
        "rms-norm" => decode_rms_norm(attrs),
        "rope" => {
            let matched = match_attrs(attrs, &["pos", "dim"])?;
            Ok(AirTensorOp::Rope {
                pos: decode_i64_atom(matched[0])?,
                dim: decode_i64_atom(matched[1])?,
            })
        }
        "batched-attention" => {
            let matched = match_attrs(
                attrs,
                &[
                    "policy", "kv-heads", "q-per-kv", "seq", "head-dim", "hidden",
                ],
            )?;
            Ok(AirTensorOp::BatchedAttention {
                policy: decode_attention_policy(matched[0])?,
                kv_heads: decode_i64_atom(matched[1])?,
                q_per_kv: decode_i64_atom(matched[2])?,
                seq: decode_i64_atom(matched[3])?,
                head_dim: decode_i64_atom(matched[4])?,
                hidden: decode_i64_atom(matched[5])?,
            })
        }
        "lt" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Lt),
        "gt" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Gt),
        "lt-eq" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::LtEq),
        "gt-eq" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::GtEq),
        "eq" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Eq),
        "not-eq" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::NotEq),
        "and" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::And),
        "or" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Or),
        "not" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Not),
        "select" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Select),
        "gather" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Gather),
        "scatter-add" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::ScatterAdd),
        "indexed-gather" => {
            let matched = match_attrs(attrs, &["axis"])?;
            Ok(AirTensorOp::IndexedGather {
                axis: decode_u32_atom(matched[0])?,
            })
        }
        "indexed-scatter" => {
            let matched = match_attrs(attrs, &["axis", "policy"])?;
            Ok(AirTensorOp::IndexedScatter {
                axis: decode_u32_atom(matched[0])?,
                policy: decode_scatter_policy(matched[1])?,
            })
        }
        "scan" => {
            let matched = match_attrs(attrs, &["combine"])?;
            match matched[0] {
                [def] => Ok(AirTensorOp::Scan {
                    combine: decode_def(def)?,
                }),
                _ => Err(malformed("scan combine expects (def D)")),
            }
        }
        "detach" => expect_no_attrs(op_sym, attrs).map(|()| AirTensorOp::Detach),
        // Refuse collapsing distinct live variants onto one wire symbol.
        "cross_entropy" => Err(malformed(
            "use cross-entropy or cross-entropy-integer, not cross_entropy",
        )),
        other => Err(unsupported(format!("unknown tensor op {other}"))),
    }
}

fn decode_rms_norm(attrs: &[Sexp]) -> Result<AirTensorOp, ExprCodecError> {
    let mut axis = None;
    let mut epsilon_bits = None;
    let mut epsilon_operand = false;
    for attr in attrs {
        let Sexp::List(parts) = attr else {
            return Err(malformed("rms-norm attribute must be a list"));
        };
        let Some(Sexp::Symbol(name)) = parts.first() else {
            return Err(malformed("rms-norm attribute must start with a symbol"));
        };
        match name.as_str() {
            "axis" => {
                if axis.replace(decode_i64_atom_parts(&parts[1..])?).is_some() {
                    return Err(malformed("duplicate rms-norm axis"));
                }
            }
            "epsilon-bits" => {
                if epsilon_operand {
                    return Err(malformed(
                        "rms-norm cannot mix epsilon-bits and epsilon-operand",
                    ));
                }
                if epsilon_bits
                    .replace(decode_u64_atom_parts(&parts[1..])?)
                    .is_some()
                {
                    return Err(malformed("duplicate rms-norm epsilon-bits"));
                }
            }
            "epsilon-operand" => {
                if parts.len() != 1 {
                    return Err(malformed("epsilon-operand takes no arguments"));
                }
                if epsilon_bits.is_some() {
                    return Err(malformed(
                        "rms-norm cannot mix epsilon-bits and epsilon-operand",
                    ));
                }
                if epsilon_operand {
                    return Err(malformed("duplicate rms-norm epsilon-operand"));
                }
                epsilon_operand = true;
            }
            other => {
                return Err(malformed(format!("unknown rms-norm attribute {other}")));
            }
        }
    }
    let Some(axis) = axis else {
        return Err(malformed("rms-norm requires (axis K)"));
    };
    if !epsilon_operand && epsilon_bits.is_none() {
        return Err(malformed(
            "rms-norm requires (epsilon-bits U) or (epsilon-operand)",
        ));
    }
    Ok(AirTensorOp::RmsNorm { axis, epsilon_bits })
}

fn encode_scaled_contraction(
    contract: &ScaledContraction,
    args: &[AirValueId],
    interner: &Interner,
) -> Result<Sexp, ExprCodecError> {
    let expected = 3 + usize::from(contract.operand.biases.is_some());
    if args.len() != expected {
        return Err(malformed(format!(
            "scaled-contraction expects {expected} value args (peer, weights, scales[, biases])"
        )));
    }
    let mut operand_fields = vec![
        named_type("weights", contract.operand.weights),
        named_type("scales", contract.operand.scales),
    ];
    if let Some(biases) = contract.operand.biases {
        operand_fields.push(named_type("biases", biases));
    }
    let mut parts = vec![
        Sexp::Symbol("scaled-contraction".into()),
        named_symbol("orientation", orientation_word(contract.orientation)),
        named_type("peer", contract.peer),
        named_type("element", contract.element),
        Sexp::List(
            std::iter::once(Sexp::Symbol("operand".into()))
                .chain(operand_fields)
                .collect(),
        ),
        Sexp::List(vec![
            Sexp::Symbol("evidence".into()),
            Sexp::List(vec![
                Sexp::Symbol("rows".into()),
                encode_axis_size(contract.evidence.rows, interner)?,
            ]),
            Sexp::List(vec![
                Sexp::Symbol("contracted".into()),
                encode_axis_size(contract.evidence.contracted, interner)?,
            ]),
            named_u64("groups", contract.evidence.groups),
            Sexp::List(vec![
                Sexp::Symbol("group-width".into()),
                encode_group_width(&contract.evidence.group_width, interner)?,
            ]),
        ]),
    ];
    parts.extend(args.iter().copied().map(encode_value));
    Ok(Sexp::List(parts))
}

fn decode_scaled_contraction(
    parts: &[Sexp],
    interner: &mut Interner,
) -> Result<AirExpr, ExprCodecError> {
    if parts.len() < 2 {
        return Err(malformed("scaled-contraction expects metadata and args"));
    }
    let mut meta = Vec::new();
    let mut args = Vec::new();
    let mut seen_args = false;
    for item in &parts[1..] {
        if decode_value(item).is_ok() {
            seen_args = true;
            args.push(decode_value(item)?);
            continue;
        }
        if seen_args {
            return Err(malformed(
                "scaled-contraction metadata must precede value args",
            ));
        }
        meta.push(item.clone());
    }
    let matched = required_fields(
        &meta,
        &["orientation", "peer", "element", "operand", "evidence"],
    )
    .map_err(|error| malformed(error.to_string()))?;
    let orientation = decode_orientation_parts(matched[0])?;
    let peer = decode_type_parts(matched[1])?;
    let element = decode_type_parts(matched[2])?;
    let operand = decode_operand(matched[3])?;
    let evidence = decode_evidence(matched[4], interner)?;
    let expected = 3 + usize::from(operand.biases.is_some());
    if args.len() != expected {
        return Err(malformed(format!(
            "scaled-contraction expects {expected} value args (peer, weights, scales[, biases])"
        )));
    }
    Ok(AirExpr::ScaledContraction {
        contract: Box::new(ScaledContraction {
            operand,
            peer,
            element,
            orientation,
            evidence,
        }),
        args,
    })
}

fn decode_operand(parts: &[Sexp]) -> Result<ScaledOperand, ExprCodecError> {
    let mut weights = None;
    let mut scales = None;
    let mut biases = None;
    for (index, field) in parts.iter().enumerate() {
        let Sexp::List(items) = field else {
            return Err(malformed(format!(
                "operand field at index {index} must be a list"
            )));
        };
        let Some(Sexp::Symbol(name)) = items.first() else {
            return Err(malformed("operand field must start with a symbol"));
        };
        match name.as_str() {
            "weights" => {
                if weights.replace(decode_type_parts(&items[1..])?).is_some() {
                    return Err(malformed("duplicate operand weights"));
                }
            }
            "scales" => {
                if scales.replace(decode_type_parts(&items[1..])?).is_some() {
                    return Err(malformed("duplicate operand scales"));
                }
            }
            "biases" => {
                if biases.replace(decode_type_parts(&items[1..])?).is_some() {
                    return Err(malformed("duplicate operand biases"));
                }
            }
            other => return Err(malformed(format!("unknown operand field {other}"))),
        }
    }
    Ok(ScaledOperand {
        weights: weights.ok_or_else(|| malformed("operand missing weights"))?,
        scales: scales.ok_or_else(|| malformed("operand missing scales"))?,
        biases,
    })
}

fn decode_evidence(
    parts: &[Sexp],
    interner: &mut Interner,
) -> Result<ScaledEvidence, ExprCodecError> {
    let matched = required_fields(parts, &["rows", "contracted", "groups", "group-width"])
        .map_err(|error| malformed(error.to_string()))?;
    Ok(ScaledEvidence {
        rows: decode_axis_size_parts(matched[0], interner)?,
        contracted: decode_axis_size_parts(matched[1], interner)?,
        groups: decode_u64_atom_parts(matched[2])?,
        group_width: decode_group_width_parts(matched[3], interner)?,
    })
}

fn encode_axis_size(size: AxisSize, interner: &Interner) -> Result<Sexp, ExprCodecError> {
    Ok(match size {
        AxisSize::Literal(n) => Sexp::List(vec![Sexp::Symbol("literal".into()), Sexp::Uint(n)]),
        AxisSize::Parameter(symbol) => Sexp::List(vec![
            Sexp::Symbol("parameter".into()),
            Sexp::Str(interner.resolve(symbol).to_owned()),
        ]),
    })
}

fn decode_axis_size_parts(
    parts: &[Sexp],
    interner: &mut Interner,
) -> Result<AxisSize, ExprCodecError> {
    match parts {
        [size] => decode_axis_size(size, interner),
        _ => Err(malformed("axis size field expects one payload")),
    }
}

fn decode_axis_size(value: &Sexp, interner: &mut Interner) -> Result<AxisSize, ExprCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("axis size must be a list"));
    };
    let Some(Sexp::Symbol(head)) = parts.first() else {
        return Err(malformed("axis size must start with a symbol"));
    };
    match head.as_str() {
        "literal" => match parts.as_slice() {
            [_, Sexp::Uint(n)] => Ok(AxisSize::Literal(*n)),
            _ => Err(malformed("axis size literal expects one unsigned integer")),
        },
        "parameter" => match parts.as_slice() {
            [_, Sexp::Str(name)] => Ok(AxisSize::Parameter(interner.intern(name))),
            _ => Err(malformed("axis size parameter expects a string")),
        },
        other => Err(malformed(format!("unknown axis size head {other}"))),
    }
}

fn encode_group_width(width: &GroupWidth, interner: &Interner) -> Result<Sexp, ExprCodecError> {
    Ok(match width {
        GroupWidth::Literal(n) => Sexp::List(vec![Sexp::Symbol("literal".into()), Sexp::Uint(*n)]),
        GroupWidth::Quotient(term) => {
            let mut parts = vec![
                Sexp::Symbol("quotient".into()),
                Sexp::List(vec![
                    Sexp::Symbol("coefficient".into()),
                    Sexp::Uint(term.coefficient),
                ]),
            ];
            for factor in &term.factors {
                parts.push(Sexp::List(vec![
                    Sexp::Symbol("factor".into()),
                    Sexp::Str(interner.resolve(*factor).to_owned()),
                ]));
            }
            Sexp::List(parts)
        }
    })
}

fn decode_group_width_parts(
    parts: &[Sexp],
    interner: &mut Interner,
) -> Result<GroupWidth, ExprCodecError> {
    match parts {
        [width] => decode_group_width(width, interner),
        _ => Err(malformed("group-width expects one payload")),
    }
}

fn decode_group_width(value: &Sexp, interner: &mut Interner) -> Result<GroupWidth, ExprCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("group-width must be a list"));
    };
    let Some(Sexp::Symbol(head)) = parts.first() else {
        return Err(malformed("group-width must start with a symbol"));
    };
    match head.as_str() {
        "literal" => match parts.as_slice() {
            [_, Sexp::Uint(n)] => Ok(GroupWidth::Literal(*n)),
            _ => Err(malformed(
                "group-width literal expects one unsigned integer",
            )),
        },
        "quotient" => {
            if parts.len() < 2 {
                return Err(malformed("quotient expects (coefficient U)"));
            }
            let mut coefficient = None;
            let mut factors = Vec::new();
            for field in &parts[1..] {
                let Sexp::List(items) = field else {
                    return Err(malformed("quotient field must be a list"));
                };
                let Some(Sexp::Symbol(name)) = items.first() else {
                    return Err(malformed("quotient field must start with a symbol"));
                };
                match name.as_str() {
                    "coefficient" => {
                        if coefficient
                            .replace(decode_u64_atom_parts(&items[1..])?)
                            .is_some()
                        {
                            return Err(malformed("duplicate quotient coefficient"));
                        }
                    }
                    "factor" => match items.as_slice() {
                        [_, Sexp::Str(name)] => factors.push(interner.intern(name)),
                        _ => return Err(malformed("factor expects a string")),
                    },
                    other => {
                        return Err(malformed(format!("unknown quotient field {other}")));
                    }
                }
            }
            Ok(GroupWidth::Quotient(CountTerm {
                coefficient: coefficient
                    .ok_or_else(|| malformed("quotient missing coefficient"))?,
                factors,
            }))
        }
        other => Err(malformed(format!("unknown group-width head {other}"))),
    }
}

fn encode_shape_size(shape: IndexId, axis: Option<i64>) -> Sexp {
    let mut parts = vec![Sexp::Symbol("shape-size".into()), encode_index(shape)];
    if let Some(axis) = axis {
        parts.push(named_i64("axis", axis));
    }
    Sexp::List(parts)
}

fn decode_shape_size(parts: &[Sexp]) -> Result<AirExpr, ExprCodecError> {
    match parts {
        [_, shape] => Ok(AirExpr::ShapeSize {
            shape: decode_index(shape)?,
            axis: None,
        }),
        [_, shape, axis] => {
            let Sexp::List(axis_parts) = axis else {
                return Err(malformed("shape-size axis must be (axis K)"));
            };
            let Some(Sexp::Symbol(name)) = axis_parts.first() else {
                return Err(malformed("shape-size axis must start with a symbol"));
            };
            if name != "axis" {
                return Err(malformed("shape-size optional field must be axis"));
            }
            Ok(AirExpr::ShapeSize {
                shape: decode_index(shape)?,
                axis: Some(decode_i64_atom_parts(&axis_parts[1..])?),
            })
        }
        _ => Err(malformed("shape-size expects iN and optional (axis K)")),
    }
}

fn encode_value(id: AirValueId) -> Sexp {
    Sexp::Symbol(format!("v{}", id.0))
}

fn decode_value(value: &Sexp) -> Result<AirValueId, ExprCodecError> {
    Ok(AirValueId(decode_prefixed_handle(value, 'v')?))
}

fn encode_index(id: IndexId) -> Sexp {
    Sexp::Symbol(format!("i{}", id.0))
}

fn decode_index(value: &Sexp) -> Result<IndexId, ExprCodecError> {
    Ok(IndexId(decode_prefixed_handle(value, 'i')?))
}

fn encode_type_handle(id: TypeId) -> Sexp {
    Sexp::Symbol(format!("t{}", id.0))
}

fn decode_type_handle(value: &Sexp) -> Result<TypeId, ExprCodecError> {
    Ok(TypeId(decode_prefixed_handle(value, 't')?))
}

fn encode_def(id: DefId) -> Sexp {
    Sexp::List(vec![
        Sexp::Symbol("def".into()),
        Sexp::Uint(u64::from(id.0)),
    ])
}

fn decode_def(value: &Sexp) -> Result<DefId, ExprCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("def must be a list"));
    };
    match parts.as_slice() {
        [Sexp::Symbol(tag), Sexp::Uint(n)] if tag == "def" => {
            let id = u32::try_from(*n).map_err(|_| malformed("def id exceeds u32"))?;
            Ok(DefId(id))
        }
        [Sexp::Symbol(tag), Sexp::Int(n)] if tag == "def" => {
            let id =
                u32::try_from(*n).map_err(|_| malformed("def id must be a non-negative u32"))?;
            Ok(DefId(id))
        }
        _ => Err(malformed("def expects (def N)")),
    }
}

fn decode_prefixed_handle(value: &Sexp, prefix: char) -> Result<u32, ExprCodecError> {
    let Sexp::Symbol(name) = value else {
        return Err(malformed(format!("expected {prefix}N handle")));
    };
    let Some(digits) = name.strip_prefix(prefix) else {
        return Err(malformed(format!("invalid handle {name}")));
    };
    if digits.is_empty()
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(malformed(format!("invalid handle {name}")));
    }
    digits
        .parse::<u32>()
        .map_err(|_| malformed(format!("invalid handle {name}")))
}

fn named_type(name: &str, id: TypeId) -> Sexp {
    Sexp::List(vec![Sexp::Symbol(name.into()), encode_type_handle(id)])
}

fn decode_type_parts(parts: &[Sexp]) -> Result<TypeId, ExprCodecError> {
    match parts {
        [value] => decode_type_handle(value),
        _ => Err(malformed("type field expects one tN")),
    }
}

fn named_symbol(name: &str, word: &str) -> Sexp {
    Sexp::List(vec![Sexp::Symbol(name.into()), Sexp::Symbol(word.into())])
}

fn named_bool(name: &str, value: bool) -> Sexp {
    Sexp::List(vec![
        Sexp::Symbol(name.into()),
        Sexp::Symbol(if value { "true" } else { "false" }.into()),
    ])
}

fn named_i64(name: &str, value: i64) -> Sexp {
    Sexp::List(vec![
        Sexp::Symbol(name.into()),
        Sexp::Int(i128::from(value)),
    ])
}

fn named_u64(name: &str, value: u64) -> Sexp {
    Sexp::List(vec![Sexp::Symbol(name.into()), Sexp::Uint(value)])
}

fn named_u32(name: &str, value: u32) -> Sexp {
    named_u64(name, u64::from(value))
}

fn named_usize(name: &str, value: usize) -> Result<Sexp, ExprCodecError> {
    let value = u64::try_from(value).map_err(|_| malformed(format!("{name} exceeds u64")))?;
    Ok(named_u64(name, value))
}

fn named_uints(name: &str, values: impl IntoIterator<Item = u64>) -> Sexp {
    let mut parts = vec![Sexp::Symbol(name.into())];
    parts.extend(values.into_iter().map(Sexp::Uint));
    Sexp::List(parts)
}

fn list1(head: &str) -> Sexp {
    Sexp::List(vec![Sexp::Symbol(head.into())])
}

fn expect_no_attrs(op: &str, attrs: &[Sexp]) -> Result<(), ExprCodecError> {
    if attrs.is_empty() {
        Ok(())
    } else {
        Err(malformed(format!("tensor op {op} takes no attributes")))
    }
}

fn match_attrs<'a>(
    attrs: &'a [Sexp],
    required: &[&str],
) -> Result<Vec<&'a [Sexp]>, ExprCodecError> {
    required_fields(attrs, required).map_err(|error| malformed(error.to_string()))
}

fn decode_i64_atom(parts: &[Sexp]) -> Result<i64, ExprCodecError> {
    decode_i64_atom_parts(parts)
}

fn decode_i64_atom_parts(parts: &[Sexp]) -> Result<i64, ExprCodecError> {
    match parts {
        [Sexp::Int(n)] => i64::try_from(*n).map_err(|_| malformed("i64 out of range")),
        [Sexp::Uint(n)] => i64::try_from(*n).map_err(|_| malformed("i64 out of range")),
        _ => Err(malformed("expected one signed integer atom")),
    }
}

fn decode_u64_atom(parts: &[Sexp]) -> Result<u64, ExprCodecError> {
    decode_u64_atom_parts(parts)
}

fn decode_u64_atom_parts(parts: &[Sexp]) -> Result<u64, ExprCodecError> {
    match parts {
        [Sexp::Uint(n)] => Ok(*n),
        [Sexp::Int(n)] if *n >= 0 => u64::try_from(*n).map_err(|_| malformed("u64 out of range")),
        _ => Err(malformed("expected one unsigned integer atom")),
    }
}

fn decode_u32_atom(parts: &[Sexp]) -> Result<u32, ExprCodecError> {
    u32::try_from(decode_u64_atom(parts)?).map_err(|_| malformed("u32 out of range"))
}

fn decode_usize_atom(parts: &[Sexp]) -> Result<usize, ExprCodecError> {
    usize::try_from(decode_u64_atom(parts)?).map_err(|_| malformed("usize out of range"))
}

fn decode_bool_atom(parts: &[Sexp]) -> Result<bool, ExprCodecError> {
    match parts {
        [Sexp::Symbol(word)] if word == "true" => Ok(true),
        [Sexp::Symbol(word)] if word == "false" => Ok(false),
        [Sexp::Bool(value)] => Ok(*value),
        _ => Err(malformed("expected true or false")),
    }
}

fn decode_u8_list(parts: &[Sexp]) -> Result<Vec<u8>, ExprCodecError> {
    parts
        .iter()
        .map(|item| match item {
            Sexp::Uint(n) => u8::try_from(*n).map_err(|_| malformed("axis exceeds u8")),
            Sexp::Int(n) => u8::try_from(*n).map_err(|_| malformed("axis exceeds u8")),
            _ => Err(malformed("axes entries must be integers")),
        })
        .collect()
}

fn orientation_word(orientation: ScaledOrientation) -> &'static str {
    match orientation {
        ScaledOrientation::Left => "left",
        ScaledOrientation::TransposedLeft => "transposed-left",
        ScaledOrientation::TransposedRight => "transposed-right",
        ScaledOrientation::UntransposedRight => "untransposed-right",
    }
}

fn decode_orientation_parts(parts: &[Sexp]) -> Result<ScaledOrientation, ExprCodecError> {
    match parts {
        [Sexp::Symbol(word)] => match word.as_str() {
            "left" => Ok(ScaledOrientation::Left),
            "transposed-left" => Ok(ScaledOrientation::TransposedLeft),
            "transposed-right" => Ok(ScaledOrientation::TransposedRight),
            "untransposed-right" => Ok(ScaledOrientation::UntransposedRight),
            other => Err(malformed(format!("unknown orientation {other}"))),
        },
        _ => Err(malformed("orientation expects one symbol")),
    }
}

fn attention_policy_word(policy: BuiltinAttentionPolicy) -> &'static str {
    match policy {
        BuiltinAttentionPolicy::Full => "full",
        BuiltinAttentionPolicy::Causal => "causal",
    }
}

fn decode_attention_policy(parts: &[Sexp]) -> Result<BuiltinAttentionPolicy, ExprCodecError> {
    match parts {
        [Sexp::Symbol(word)] => BuiltinAttentionPolicy::from_name(word)
            .ok_or_else(|| malformed(format!("unknown attention policy {word}"))),
        _ => Err(malformed("attention policy expects one symbol")),
    }
}

fn scatter_policy_word(policy: IndexedScatterPolicy) -> &'static str {
    match policy {
        IndexedScatterPolicy::Overwrite => "overwrite",
        IndexedScatterPolicy::Sum => "sum",
        IndexedScatterPolicy::Product => "product",
        IndexedScatterPolicy::Max => "max",
        IndexedScatterPolicy::Min => "min",
    }
}

fn decode_scatter_policy(parts: &[Sexp]) -> Result<IndexedScatterPolicy, ExprCodecError> {
    match parts {
        [Sexp::Symbol(word)] => match word.as_str() {
            "overwrite" => Ok(IndexedScatterPolicy::Overwrite),
            "sum" => Ok(IndexedScatterPolicy::Sum),
            "product" => Ok(IndexedScatterPolicy::Product),
            "max" => Ok(IndexedScatterPolicy::Max),
            "min" => Ok(IndexedScatterPolicy::Min),
            other => Err(malformed(format!("unknown scatter policy {other}"))),
        },
        _ => Err(malformed("scatter policy expects one symbol")),
    }
}

#[cfg(test)]
#[path = "routed_contraction_test.rs"]
mod routed_contraction_test;
#[cfg(test)]
#[path = "sexp_expr_test.rs"]
mod tests;

fn encode_routed_contraction(
    contract: &RoutedContraction,
    args: &[AirValueId],
    interner: &Interner,
) -> Result<Sexp, ExprCodecError> {
    if args.len() != 4 {
        return Err(malformed("routed-contraction expects four arguments"));
    }
    let mut parts = vec![Sexp::Symbol("routed-contraction".into())];
    parts.extend(
        [
            contract.bank,
            contract.ids,
            contract.gates,
            contract.x,
            contract.result,
        ]
        .into_iter()
        .map(|id| Sexp::Symbol(format!("t{}", id.0))),
    );
    for extent in contract.extents {
        parts.push(match extent {
            radix_types::routed_contraction::RoutedAxis::Literal(n) => {
                encode_axis_size(AxisSize::Literal(n), interner)?
            }
            radix_types::routed_contraction::RoutedAxis::Parameter(symbol) => {
                encode_axis_size(AxisSize::Parameter(symbol), interner)?
            }
            radix_types::routed_contraction::RoutedAxis::Runtime => {
                Sexp::List(vec![Sexp::Symbol("runtime".into())])
            }
        });
    }
    parts.extend(args.iter().copied().map(encode_value));
    Ok(Sexp::List(parts))
}

fn decode_routed_axis(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<radix_types::routed_contraction::RoutedAxis, ExprCodecError> {
    use radix_types::routed_contraction::RoutedAxis;
    if matches!(value, Sexp::List(parts) if matches!(parts.as_slice(), [Sexp::Symbol(head)] if head == "runtime"))
    {
        return Ok(RoutedAxis::Runtime);
    }
    Ok(match decode_axis_size(value, interner)? {
        AxisSize::Literal(n) => RoutedAxis::Literal(n),
        AxisSize::Parameter(symbol) => RoutedAxis::Parameter(symbol),
    })
}

fn decode_routed_contraction(
    parts: &[Sexp],
    interner: &mut Interner,
) -> Result<AirExpr, ExprCodecError> {
    if parts.len() != 15 {
        return Err(malformed(
            "routed-contraction expects five types, five extents, and four arguments",
        ));
    }
    let ty = |n| -> Result<TypeId, ExprCodecError> {
        Ok(TypeId(decode_prefixed_handle(&parts[n], 't')?))
    };
    Ok(AirExpr::RoutedContraction {
        contract: Box::new(RoutedContraction {
            bank: ty(1)?,
            ids: ty(2)?,
            gates: ty(3)?,
            x: ty(4)?,
            result: ty(5)?,
            extents: [
                decode_routed_axis(&parts[6], interner)?,
                decode_routed_axis(&parts[7], interner)?,
                decode_routed_axis(&parts[8], interner)?,
                decode_routed_axis(&parts[9], interner)?,
                decode_routed_axis(&parts[10], interner)?,
            ],
        }),
        args: parts[11..]
            .iter()
            .map(decode_value)
            .collect::<Result<_, _>>()?,
    })
}
