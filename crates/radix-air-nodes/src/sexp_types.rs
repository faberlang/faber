//! Schema-1 AIR `(types …)` section codec.
//!
//! Encodes and decodes the dense `tN` type table according to
//! `docs/design/air-wire-v1-numeric-materialization.md` and the handle rules in
//! `docs/design/air-wire-v1-graph-validation.md`. Expression and function codecs
//! are out of scope; this module owns only type payloads, ranges/policies,
//! tensor dimensions, and type references.

use radix_lexer::Interner;
use radix_sexp::sexp::Sexp;
use radix_types::{
    FloatPolicy, IndexExpr, IntPolicy, NumericWidth, Primitive, Type, TypeId, TypeTable,
    numeric_width::{resolve_ranged_float, resolve_ranged_int},
};

/// One dense schema-1 types-table entry (`t0`, `t1`, …).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AirType {
    /// Widthless exact sort (`(exact)`).
    Exact,
    /// Boolean primitive (`(bool)`).
    Bool,
    /// Plain sized numeric width (`(f64)`, `(i64)`, …).
    Width(NumericWidth),
    /// Concrete finite inclusive integer range.
    RangedInt {
        width: NumericWidth,
        policy: IntPolicy,
        lo: i128,
        hi: i128,
    },
    /// Unranged policy float cell.
    PolicyFloat {
        width: NumericWidth,
        policy: FloatPolicy,
    },
    /// Ranged policy float cell.
    RangedFloat {
        width: NumericWidth,
        policy: FloatPolicy,
        lo: FloatEndpoint,
        hi: FloatEndpoint,
        /// `true` ⇒ `inclusive` posture; `false` ⇒ `exclusive`.
        inclusive: bool,
    },
    /// Tensor with literal dimensions and an inline width or `tN` element.
    Tensor {
        element: TypeElement,
        dims: Vec<u64>,
    },
    /// Product of prior table handles (`(tuple tA tB …)`); empty `(tuple)` is unit.
    Tuple(Vec<u32>),
    /// Structural record of named prior table handles (`(record ("a" tA) …)`),
    /// sorted by ascending UTF-8 field name for deterministic wire output.
    Record(Vec<(String, u32)>),
}

/// Element of a tensor type payload: inline width/bool or a types-table handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeElement {
    /// Inline width marker (`f64`, `i32`, …).
    Width(NumericWidth),
    /// Inline boolean.
    Bool,
    /// Reference to an earlier (or same-table) handle `tN`.
    Ref(u32),
}

/// Float range endpoint on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatEndpoint {
    /// Finite binary64 bit pattern.
    Bits(u64),
    /// Open/infinite low endpoint.
    NegInf,
    /// Open/infinite high endpoint.
    PosInf,
}

/// Failure while encoding or decoding the AIR types table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeCodecError {
    /// A types entry is not a nonempty list headed by a `tN` handle.
    InvalidEntry {
        /// Zero-based index in the section body.
        index: usize,
    },
    /// Handle spelling is not `t` followed by a decimal index.
    InvalidHandle {
        /// Offending atom text.
        name: String,
    },
    /// Handles are not dense ascending `t0..tN-1`.
    HandleGap {
        /// Expected handle index.
        expected: u32,
        /// Found handle index.
        found: u32,
    },
    /// Duplicate `tN` in the section.
    DuplicateHandle {
        /// Duplicated handle index.
        index: u32,
    },
    /// Payload shape or vocabulary is not a schema-1 admitted type.
    UnsupportedType {
        /// Short reason.
        detail: String,
    },
    /// Malformed numeric payload (bits, bounds, policy, posture, …).
    Malformed {
        /// Short reason.
        detail: String,
    },
}

impl std::fmt::Display for TypeCodecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEntry { index } => {
                write!(f, "invalid AIR types entry at index {index}")
            }
            Self::InvalidHandle { name } => write!(f, "invalid AIR type handle {name}"),
            Self::HandleGap { expected, found } => {
                write!(
                    f,
                    "AIR type handle gap: expected t{expected}, found t{found}"
                )
            }
            Self::DuplicateHandle { index } => {
                write!(f, "duplicate AIR type handle t{index}")
            }
            Self::UnsupportedType { detail } => {
                write!(f, "unsupported AIR type: {detail}")
            }
            Self::Malformed { detail } => write!(f, "malformed AIR type: {detail}"),
        }
    }
}

impl std::error::Error for TypeCodecError {}

fn malformed(detail: impl Into<String>) -> TypeCodecError {
    TypeCodecError::Malformed {
        detail: detail.into(),
    }
}

fn unsupported(detail: impl Into<String>) -> TypeCodecError {
    TypeCodecError::UnsupportedType {
        detail: detail.into(),
    }
}

/// Encode dense type entries as a `(types …)` section body (`(t0 …) (t1 …) …`).
///
/// # Errors
/// Returns [`TypeCodecError::UnsupportedType`] when a width has no schema-1 marker.
pub fn encode_types(entries: &[AirType]) -> Result<Vec<Sexp>, TypeCodecError> {
    entries
        .iter()
        .enumerate()
        .map(|(index, ty)| {
            let handle = encode_handle(u32::try_from(index).map_err(|_| {
                unsupported(format!("type table exceeds u32 handle space at {index}"))
            })?);
            let payload = encode_type(ty)?;
            Ok(Sexp::List(vec![handle, payload]))
        })
        .collect()
}

/// Decode a `(types …)` section body into dense `t0..` entries.
///
/// # Errors
/// Rejects gaps, duplicates, malformed handles/payloads, and unsupported forms.
pub fn decode_types(body: &[Sexp]) -> Result<Vec<AirType>, TypeCodecError> {
    let mut entries = Vec::with_capacity(body.len());
    for (index, entry) in body.iter().enumerate() {
        let Sexp::List(parts) = entry else {
            return Err(TypeCodecError::InvalidEntry { index });
        };
        if parts.len() != 2 {
            return Err(TypeCodecError::InvalidEntry { index });
        }
        let handle = decode_handle(&parts[0])?;
        let expected = u32::try_from(index)
            .map_err(|_| unsupported(format!("type table exceeds u32 handle space at {index}")))?;
        if handle != expected {
            if handle < expected {
                return Err(TypeCodecError::DuplicateHandle { index: handle });
            }
            return Err(TypeCodecError::HandleGap {
                expected,
                found: handle,
            });
        }
        entries.push(decode_type(&parts[1])?);
    }
    Ok(entries)
}

/// Project live [`TypeTable`] rows into schema-1 wire forms.
///
/// `ids` is the dense emit order (`t0` = `ids[0]`, …). Referenced aggregate
/// dependencies must occur earlier in `ids`; inline tensor scalars need no row.
/// Only admitted AIR type shapes are accepted; tensor dimensions must be concrete literals.
///
/// # Errors
/// Returns [`TypeCodecError::UnsupportedType`] for types outside the v1 subset.
pub fn project_types(types: &TypeTable, ids: &[TypeId]) -> Result<Vec<AirType>, TypeCodecError> {
    project_types_inner(types, ids, None)
}

/// Project live [`TypeTable`] rows into schema-1 wire forms, resolving record
/// field names through `interner`.
///
/// # Errors
/// Returns [`TypeCodecError::UnsupportedType`] for types outside the v1 subset.
pub fn project_types_with_names(
    types: &TypeTable,
    ids: &[TypeId],
    interner: &Interner,
) -> Result<Vec<AirType>, TypeCodecError> {
    project_types_inner(types, ids, Some(interner))
}

fn project_types_inner(
    types: &TypeTable,
    ids: &[TypeId],
    interner: Option<&Interner>,
) -> Result<Vec<AirType>, TypeCodecError> {
    let mut out = Vec::with_capacity(ids.len());
    let mut prior = handroll::FxHashMap::default();
    for (index, &id) in ids.iter().enumerate() {
        out.push(project_type(types, id, &prior, interner)?);
        prior.entry(id).or_insert(index);
    }
    Ok(out)
}

/// Materialize wire entries into a fresh [`TypeTable`].
///
/// Exact slots have no live type; their handle is reserved in `exact` so later
/// codecs can still name `tN`. Non-exact entries receive a [`TypeId`].
///
/// # Errors
/// Rejects unsupported elements, bad ranges, and out-of-range type references.
pub fn materialize_types(entries: &[AirType]) -> Result<MaterializedTypes, TypeCodecError> {
    let mut types = TypeTable::new();
    let mut ids = Vec::with_capacity(entries.len());
    let mut exact = vec![false; entries.len()];
    for (index, entry) in entries.iter().enumerate() {
        match entry {
            AirType::Exact => {
                exact[index] = true;
                ids.push(None);
            }
            other => {
                let id = materialize_type(&mut types, other, &ids, &exact)?;
                ids.push(Some(id));
            }
        }
    }
    Ok(MaterializedTypes { types, ids, exact })
}

/// Result of [`materialize_types`].
#[derive(Clone)]
pub struct MaterializedTypes {
    /// Interned live types for non-exact entries.
    pub types: TypeTable,
    /// Parallel to the wire table: `Some` for live types, `None` for `(exact)`.
    pub ids: Vec<Option<TypeId>>,
    /// Parallel exact mask (`true` when the wire entry is `(exact)`).
    pub exact: Vec<bool>,
}

fn encode_handle(index: u32) -> Sexp {
    Sexp::Symbol(format!("t{index}"))
}

fn decode_handle(value: &Sexp) -> Result<u32, TypeCodecError> {
    let Sexp::Symbol(name) = value else {
        return Err(TypeCodecError::InvalidHandle {
            name: format!("{value:?}"),
        });
    };
    let Some(digits) = name.strip_prefix('t') else {
        return Err(TypeCodecError::InvalidHandle { name: name.clone() });
    };
    if digits.is_empty()
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(TypeCodecError::InvalidHandle { name: name.clone() });
    }
    digits
        .parse::<u32>()
        .map_err(|_| TypeCodecError::InvalidHandle { name: name.clone() })
}

fn encode_type(ty: &AirType) -> Result<Sexp, TypeCodecError> {
    Ok(match ty {
        AirType::Exact => list1("exact"),
        AirType::Bool => list1("bool"),
        AirType::Width(width) => Sexp::List(vec![encode_width(*width)?]),
        AirType::RangedInt {
            width,
            policy,
            lo,
            hi,
        } => Sexp::List(vec![
            Sexp::Symbol("ranged-int".into()),
            encode_width(*width)?,
            encode_int_policy(*policy),
            Sexp::Int(*lo),
            Sexp::Int(*hi),
        ]),
        AirType::PolicyFloat { width, policy } => Sexp::List(vec![
            Sexp::Symbol("policy-float".into()),
            encode_width(*width)?,
            encode_float_policy(*policy),
        ]),
        AirType::RangedFloat {
            width,
            policy,
            lo,
            hi,
            inclusive,
        } => {
            let (lo, hi) = canonical_float_endpoints(*width, *lo, *hi, *inclusive)?;
            Sexp::List(vec![
                Sexp::Symbol("ranged-float".into()),
                encode_width(*width)?,
                encode_float_policy(*policy),
                encode_float_endpoint(lo),
                encode_float_endpoint(hi),
                encode_posture(*inclusive),
            ])
        }
        AirType::Tensor { element, dims } => Sexp::List(vec![
            Sexp::Symbol("tensor".into()),
            encode_type_element(element)?,
            Sexp::List(dims.iter().copied().map(Sexp::Uint).collect()),
        ]),
        AirType::Tuple(members) => {
            let mut parts = Vec::with_capacity(1 + members.len());
            parts.push(Sexp::Symbol("tuple".into()));
            for &member in members {
                parts.push(encode_handle(member));
            }
            Sexp::List(parts)
        }
        AirType::Record(fields) => {
            let mut sorted = fields.clone();
            sorted.sort_by(|(a, _), (b, _)| a.cmp(b));
            let mut parts = Vec::with_capacity(1 + sorted.len());
            parts.push(Sexp::Symbol("record".into()));
            for (name, member) in sorted {
                parts.push(Sexp::List(vec![Sexp::Str(name), encode_handle(member)]));
            }
            Sexp::List(parts)
        }
    })
}

fn decode_type(value: &Sexp) -> Result<AirType, TypeCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("type payload must be a list"));
    };
    let Some(Sexp::Symbol(head)) = parts.first() else {
        return Err(malformed("type payload must start with a symbol"));
    };
    match head.as_str() {
        "exact" if parts.len() == 1 => Ok(AirType::Exact),
        "bool" if parts.len() == 1 => Ok(AirType::Bool),
        "ranged-int" => match parts.as_slice() {
            [_, width, policy, lo, hi] => {
                let width = decode_width(width)?;
                let policy = decode_int_policy(policy)?;
                let lo = decode_i128(lo)?;
                let hi = decode_i128(hi)?;
                // Wire integers are already concrete inclusive ends; re-check
                // containment/order with the live resolver (inclusive=true).
                resolve_ranged_int(
                    width,
                    radix_types::numeric_width::RangeEnd::Value(lo),
                    radix_types::numeric_width::RangeEnd::Value(hi),
                    true,
                )
                .map_err(|issue| malformed(format!("ranged-int ({})", issue.issue())))?;
                Ok(AirType::RangedInt {
                    width,
                    policy,
                    lo,
                    hi,
                })
            }
            _ => Err(malformed("ranged-signed expects WIDTH POLICY lo hi")),
        },
        "policy-float" => match parts.as_slice() {
            [_, width, policy] => {
                let width = decode_width(width)?;
                if !width.is_float() {
                    return Err(malformed("policy-float width must be a float width"));
                }
                Ok(AirType::PolicyFloat {
                    width,
                    policy: decode_float_policy(policy)?,
                })
            }
            _ => Err(malformed("policy-float expects WIDTH POLICY")),
        },
        "ranged-float" => match parts.as_slice() {
            [_, width, policy, lo, hi, posture] => {
                let width = decode_width(width)?;
                if !width.is_float() {
                    return Err(malformed("ranged-float width must be a float width"));
                }
                let policy = decode_float_policy(policy)?;
                let lo = decode_float_endpoint(lo)?;
                let hi = decode_float_endpoint(hi)?;
                let inclusive = decode_posture(posture)?;
                let (lo, hi) = canonical_float_endpoints(width, lo, hi, inclusive)?;
                Ok(AirType::RangedFloat {
                    width,
                    policy,
                    lo,
                    hi,
                    inclusive,
                })
            }
            _ => Err(malformed("ranged-float expects WIDTH POLICY LO HI POSTURE")),
        },
        "tensor" => match parts.as_slice() {
            [_, element, dims] => Ok(AirType::Tensor {
                element: decode_type_element(element)?,
                dims: decode_dims(dims)?,
            }),
            _ => Err(malformed("tensor expects ELEMENT DIMS")),
        },
        "tuple" => {
            // Empty `(tuple)` is the unit type; project_type emits it for Type::Tuple([]).
            let mut members = Vec::with_capacity(parts.len().saturating_sub(1));
            for member in &parts[1..] {
                members.push(decode_handle(member)?);
            }
            Ok(AirType::Tuple(members))
        }
        "record" => {
            let mut fields = Vec::with_capacity(parts.len().saturating_sub(1));
            let mut seen = handroll::FxHashSet::default();
            for field in &parts[1..] {
                let Sexp::List(pair) = field else {
                    return Err(malformed("record field must be (\"name\" tN)"));
                };
                match pair.as_slice() {
                    [Sexp::Str(name), ty] => {
                        if !seen.insert(name.clone()) {
                            return Err(malformed(format!("duplicate record field {name}")));
                        }
                        fields.push((name.clone(), decode_handle(ty)?));
                    }
                    _ => return Err(malformed("record field must be (\"name\" tN)")),
                }
            }
            fields.sort_by(|(a, _), (b, _)| a.cmp(b));
            Ok(AirType::Record(fields))
        }
        // Plain width form: `(f64)`, `(i64)`, …
        marker if parts.len() == 1 => {
            if marker == "inf" {
                return Err(unsupported("unbounded integer width inf"));
            }
            match decode_width_marker(marker) {
                Ok(width) => Ok(AirType::Width(width)),
                Err(_) => Err(unsupported(format!("unknown type head {marker}"))),
            }
        }
        other => Err(unsupported(format!("unknown type head {other}"))),
    }
}

fn encode_type_element(element: &TypeElement) -> Result<Sexp, TypeCodecError> {
    Ok(match element {
        TypeElement::Width(width) => encode_width(*width)?,
        TypeElement::Bool => Sexp::Symbol("bool".into()),
        TypeElement::Ref(index) => encode_handle(*index),
    })
}

fn decode_type_element(value: &Sexp) -> Result<TypeElement, TypeCodecError> {
    match value {
        Sexp::Symbol(name) if name == "bool" => Ok(TypeElement::Bool),
        Sexp::Symbol(name) if name.starts_with('t') && decode_handle(value).is_ok() => {
            Ok(TypeElement::Ref(decode_handle(value)?))
        }
        Sexp::Symbol(name) => Ok(TypeElement::Width(decode_width_marker(name)?)),
        _ => Err(malformed("tensor element must be a width, bool, or tN")),
    }
}

fn encode_width(width: NumericWidth) -> Result<Sexp, TypeCodecError> {
    if width.is_unbounded() {
        return Err(unsupported("unbounded integer width inf"));
    }
    let Some(marker) = width.shorthand_marker() else {
        return Err(unsupported(format!(
            "width {} has no schema-1 shorthand marker",
            width.faber_marker()
        )));
    };
    Ok(Sexp::Symbol(marker.into()))
}

fn decode_width(value: &Sexp) -> Result<NumericWidth, TypeCodecError> {
    match value {
        Sexp::Symbol(marker) => decode_width_marker(marker),
        _ => Err(malformed("expected width marker symbol")),
    }
}

fn decode_width_marker(marker: &str) -> Result<NumericWidth, TypeCodecError> {
    if marker == "inf" {
        return Err(unsupported("unbounded integer width inf"));
    }
    if let Ok(width) = NumericWidth::from_marker(marker, Primitive::Int) {
        return Ok(width);
    }
    if let Ok(width) = NumericWidth::from_marker(marker, Primitive::Float) {
        return Ok(width);
    }
    Err(malformed(format!("unknown width marker {marker}")))
}

fn encode_int_policy(policy: IntPolicy) -> Sexp {
    Sexp::Symbol(policy.word().into())
}

fn decode_int_policy(value: &Sexp) -> Result<IntPolicy, TypeCodecError> {
    match value {
        Sexp::Symbol(word) if word == "trapping" => Ok(IntPolicy::Trapping),
        Sexp::Symbol(word) if word == "wrapping" => Ok(IntPolicy::Wrapping),
        Sexp::Symbol(word) if word == "saturating" => Ok(IntPolicy::Saturating),
        _ => Err(malformed("unknown signed policy")),
    }
}

fn encode_float_policy(policy: FloatPolicy) -> Sexp {
    Sexp::Symbol(policy.word().into())
}

fn decode_float_policy(value: &Sexp) -> Result<FloatPolicy, TypeCodecError> {
    match value {
        Sexp::Symbol(word) if word == "trapping" => Ok(FloatPolicy::Trapping),
        Sexp::Symbol(word) if word == "saturating" => Ok(FloatPolicy::Saturating),
        Sexp::Symbol(word) if word == "wrapping" => {
            Err(malformed("wrapping is not a float policy"))
        }
        _ => Err(malformed("unknown float policy")),
    }
}

fn encode_posture(inclusive: bool) -> Sexp {
    Sexp::Symbol(if inclusive {
        "inclusive".into()
    } else {
        "exclusive".into()
    })
}

fn decode_posture(value: &Sexp) -> Result<bool, TypeCodecError> {
    match value {
        Sexp::Symbol(word) if word == "inclusive" => Ok(true),
        Sexp::Symbol(word) if word == "exclusive" => Ok(false),
        _ => Err(malformed("posture must be inclusive or exclusive")),
    }
}

fn encode_float_endpoint(endpoint: FloatEndpoint) -> Sexp {
    match endpoint {
        FloatEndpoint::Bits(bits) => Sexp::List(vec![
            Sexp::Symbol("bits".into()),
            // Handroll refuses bare `#…` atoms; the symbol content is still `#x` +
            // 16 uppercase hex digits and prints bar-quoted.
            Sexp::Symbol(format!("#x{bits:016X}")),
        ]),
        FloatEndpoint::NegInf => Sexp::Symbol("neg_inf".into()),
        FloatEndpoint::PosInf => Sexp::Symbol("pos_inf".into()),
    }
}

fn decode_float_endpoint(value: &Sexp) -> Result<FloatEndpoint, TypeCodecError> {
    match value {
        Sexp::Symbol(word) if word == "neg_inf" => Ok(FloatEndpoint::NegInf),
        Sexp::Symbol(word) if word == "pos_inf" => Ok(FloatEndpoint::PosInf),
        Sexp::List(parts) => match parts.as_slice() {
            [Sexp::Symbol(tag), Sexp::Symbol(hex)] if tag == "bits" => {
                Ok(FloatEndpoint::Bits(decode_bits_hex(hex)?))
            }
            _ => Err(malformed("finite float endpoint must be (bits #x…)")),
        },
        Sexp::Float(_) => Err(malformed(
            "bare float tokens are not float endpoint identity",
        )),
        _ => Err(malformed("expected bits, neg_inf, or pos_inf endpoint")),
    }
}

fn decode_bits_hex(text: &str) -> Result<u64, TypeCodecError> {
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

fn decode_i128(value: &Sexp) -> Result<i128, TypeCodecError> {
    match value {
        Sexp::Int(n) => Ok(*n),
        // Accept unsigned atoms for non-negative bounds written without a sign.
        Sexp::Uint(n) => Ok(i128::from(*n)),
        _ => Err(malformed("expected signed integer bound")),
    }
}

fn decode_dims(value: &Sexp) -> Result<Vec<u64>, TypeCodecError> {
    let Sexp::List(parts) = value else {
        return Err(malformed("tensor dims must be a list"));
    };
    parts
        .iter()
        .map(|dim| match dim {
            Sexp::Uint(n) => Ok(*n),
            _ => Err(malformed("tensor dim must be an unsigned integer")),
        })
        .collect()
}

/// One endpoint conversion for decode and encode: keep the bounds
/// `resolve_ranged_float` would store, with positive zero and symbolic infinities.
fn canonical_float_endpoints(
    width: NumericWidth,
    lo: FloatEndpoint,
    hi: FloatEndpoint,
    inclusive: bool,
) -> Result<(FloatEndpoint, FloatEndpoint), TypeCodecError> {
    let lo_f = endpoint_to_f64(lo, true)?;
    let hi_f = endpoint_to_f64(hi, false)?;
    let (lo_f, hi_f) = resolve_ranged_float(width, lo_f, hi_f, inclusive)
        .map_err(|issue| malformed(format!("ranged-float bounds rejected ({})", issue.issue())))?;
    Ok((
        bits_to_endpoint(lo_f.to_bits(), true)?,
        bits_to_endpoint(hi_f.to_bits(), false)?,
    ))
}

fn endpoint_to_f64(endpoint: FloatEndpoint, is_low: bool) -> Result<f64, TypeCodecError> {
    match endpoint {
        FloatEndpoint::Bits(bits) => {
            let value = f64::from_bits(bits);
            if value.is_nan() {
                return Err(malformed("NaN float endpoints are rejected"));
            }
            Ok(value)
        }
        FloatEndpoint::NegInf if is_low => Ok(f64::NEG_INFINITY),
        FloatEndpoint::PosInf if !is_low => Ok(f64::INFINITY),
        FloatEndpoint::NegInf => Err(malformed("neg_inf is only valid as a low endpoint")),
        FloatEndpoint::PosInf => Err(malformed("pos_inf is only valid as a high endpoint")),
    }
}

fn list1(head: &str) -> Sexp {
    Sexp::List(vec![Sexp::Symbol(head.into())])
}

fn project_type(
    types: &TypeTable,
    id: TypeId,
    table: &handroll::FxHashMap<TypeId, usize>,
    interner: Option<&Interner>,
) -> Result<AirType, TypeCodecError> {
    match types.get(id) {
        Type::Alias(_, inner) | Type::Ref(_, inner) => project_type(types, *inner, table, interner),
        Type::Primitive(Primitive::Bool) => Ok(AirType::Bool),
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            Ok(AirType::Width(NumericWidth::I64))
        }
        Type::Primitive(Primitive::Float) => Ok(AirType::Width(NumericWidth::F64)),
        Type::Primitive(Primitive::Unsigned) => Ok(AirType::Width(NumericWidth::U64)),
        Type::Primitive(Primitive::Decimal) => Ok(AirType::Width(NumericWidth::D64)),
        Type::SizedNumeric(_, width) => {
            if width.is_unbounded() {
                return Err(unsupported("unbounded integer width inf"));
            }
            Ok(AirType::Width(*width))
        }
        Type::ModularWord(width) => {
            let (lo, hi) = width
                .integer_range()
                .ok_or_else(|| unsupported("modular word without integer range"))?;
            Ok(AirType::RangedInt {
                width: *width,
                policy: IntPolicy::Wrapping,
                lo,
                hi,
            })
        }
        Type::SaturatingWord(width) => {
            let (lo, hi) = width
                .integer_range()
                .ok_or_else(|| unsupported("saturating word without integer range"))?;
            Ok(AirType::RangedInt {
                width: *width,
                policy: IntPolicy::Saturating,
                lo,
                hi,
            })
        }
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => Ok(AirType::RangedInt {
            width: *width,
            policy: *policy,
            lo: *lo,
            hi: *hi,
        }),
        Type::PolicyFloat(policy, width) => Ok(AirType::PolicyFloat {
            width: *width,
            policy: *policy,
        }),
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => Ok(AirType::RangedFloat {
            width: *width,
            policy: *policy,
            lo: bits_to_endpoint(*lo, true)?,
            hi: bits_to_endpoint(*hi, false)?,
            inclusive: *hi_inclusive,
        }),
        Type::Tensor(element, shape) => Ok(AirType::Tensor {
            element: project_element(types, *element, table)?,
            dims: project_dims(types, *shape)?,
        }),
        Type::Tuple(members) => {
            let mut handles = Vec::with_capacity(members.len());
            for member in members {
                let Some(index) = table.get(member).copied() else {
                    return Err(unsupported("tuple member missing from dense types table"));
                };
                let index =
                    u32::try_from(index).map_err(|_| unsupported("tuple handle overflow"))?;
                handles.push(index);
            }
            Ok(AirType::Tuple(handles))
        }
        Type::Record(fields) => {
            let Some(interner) = interner else {
                return Err(unsupported(
                    "record type projection requires a symbol interner",
                ));
            };
            let mut entries = Vec::with_capacity(fields.len());
            for (name, member) in fields {
                let Some(index) = table.get(member).copied() else {
                    return Err(unsupported("record field missing from dense types table"));
                };
                let index =
                    u32::try_from(index).map_err(|_| unsupported("record handle overflow"))?;
                entries.push((interner.resolve(*name).to_owned(), index));
            }
            entries.sort_by(|(a, _), (b, _)| a.cmp(b));
            Ok(AirType::Record(entries))
        }
        other => Err(unsupported(format!(
            "type variant not admitted on AIR wire: {other:?}"
        ))),
    }
}

fn bits_to_endpoint(bits: u64, is_low: bool) -> Result<FloatEndpoint, TypeCodecError> {
    let value = f64::from_bits(bits);
    if value.is_nan() {
        return Err(malformed("NaN float endpoints are rejected"));
    }
    if value == f64::NEG_INFINITY {
        if is_low {
            return Ok(FloatEndpoint::NegInf);
        }
        return Err(malformed("neg_inf is only valid as a low endpoint"));
    }
    if value == f64::INFINITY {
        if !is_low {
            return Ok(FloatEndpoint::PosInf);
        }
        return Err(malformed("pos_inf is only valid as a high endpoint"));
    }
    Ok(FloatEndpoint::Bits(bits))
}

fn project_element(
    types: &TypeTable,
    element: TypeId,
    table: &handroll::FxHashMap<TypeId, usize>,
) -> Result<TypeElement, TypeCodecError> {
    if let Some(index) = table.get(&element).copied() {
        let index = u32::try_from(index).map_err(|_| unsupported("element handle overflow"))?;
        // Prefer inline markers for plain widths/bool so emit matches the docs;
        // still accept `tN` on decode. Nested compound elements keep the handle.
        match types.get(element) {
            Type::Primitive(Primitive::Bool) => return Ok(TypeElement::Bool),
            Type::SizedNumeric(_, width) if width.shorthand_marker().is_some() => {
                return Ok(TypeElement::Width(*width));
            }
            Type::Primitive(Primitive::Int | Primitive::Signed) => {
                return Ok(TypeElement::Width(NumericWidth::I64));
            }
            Type::Primitive(Primitive::Float) => return Ok(TypeElement::Width(NumericWidth::F64)),
            Type::Primitive(Primitive::Unsigned) => {
                return Ok(TypeElement::Width(NumericWidth::U64));
            }
            Type::Primitive(Primitive::Decimal) => {
                return Ok(TypeElement::Width(NumericWidth::D64));
            }
            _ => return Ok(TypeElement::Ref(index)),
        }
    }
    match types.get(element) {
        Type::Primitive(Primitive::Bool) => Ok(TypeElement::Bool),
        Type::SizedNumeric(_, width) => Ok(TypeElement::Width(*width)),
        Type::Primitive(Primitive::Int | Primitive::Signed) => {
            Ok(TypeElement::Width(NumericWidth::I64))
        }
        Type::Primitive(Primitive::Float) => Ok(TypeElement::Width(NumericWidth::F64)),
        Type::Primitive(Primitive::Unsigned) => Ok(TypeElement::Width(NumericWidth::U64)),
        Type::Primitive(Primitive::Decimal) => Ok(TypeElement::Width(NumericWidth::D64)),
        _ => Err(unsupported(
            "tensor element must be an admitted scalar or a table handle",
        )),
    }
}

fn project_dims(
    types: &TypeTable,
    shape: radix_types::IndexId,
) -> Result<Vec<u64>, TypeCodecError> {
    match types.get_index(shape) {
        IndexExpr::Literal(n) => Ok(vec![*n]),
        IndexExpr::Tuple(dims) => dims
            .iter()
            .map(|dim| match types.get_index(*dim) {
                IndexExpr::Literal(n) => Ok(*n),
                _ => Err(unsupported(
                    "tensor dimensions must be concrete literals in schema 1",
                )),
            })
            .collect(),
        IndexExpr::Unspecified => Err(unsupported("unspecified tensor shape")),
        _ => Err(unsupported(
            "tensor dimensions must be concrete literals in schema 1",
        )),
    }
}

fn materialize_type(
    types: &mut TypeTable,
    entry: &AirType,
    prior: &[Option<TypeId>],
    exact: &[bool],
) -> Result<TypeId, TypeCodecError> {
    match entry {
        AirType::Exact => Err(unsupported("exact slots are reserved by the caller")),
        AirType::Bool => Ok(types.primitive(Primitive::Bool)),
        AirType::Width(width) => {
            if width.is_unbounded() {
                return Err(unsupported("unbounded integer width inf"));
            }
            let prim = if width.is_float() {
                Primitive::Float
            } else {
                Primitive::Int
            };
            Ok(types.sized_numeric(prim, *width))
        }
        AirType::RangedInt {
            width,
            policy,
            lo,
            hi,
        } => {
            // Match decode_type: refuse out-of-width / empty ranges before intern.
            resolve_ranged_int(
                *width,
                radix_types::numeric_width::RangeEnd::Value(*lo),
                radix_types::numeric_width::RangeEnd::Value(*hi),
                true,
            )
            .map_err(|issue| malformed(format!("ranged-int ({})", issue.issue())))?;
            Ok(types.ranged_int(*policy, *width, *lo, *hi))
        }
        AirType::PolicyFloat { width, policy } => {
            if !width.is_float() {
                return Err(malformed("policy-float width must be a float width"));
            }
            Ok(types.intern(Type::PolicyFloat(*policy, *width)))
        }
        AirType::RangedFloat {
            width,
            policy,
            lo,
            hi,
            inclusive,
        } => {
            let (lo, hi) = canonical_float_endpoints(*width, *lo, *hi, *inclusive)?;
            let lo_f = endpoint_to_f64(lo, true)?;
            let hi_f = endpoint_to_f64(hi, false)?;
            Ok(types.ranged_float(*policy, *width, lo_f, hi_f, *inclusive))
        }
        AirType::Tensor { element, dims } => {
            let element_ty = materialize_element(types, element, prior, exact)?;
            let shape = materialize_dims(types, dims);
            Ok(types.tensor_with_shape(element_ty, shape))
        }
        AirType::Tuple(members) => {
            let mut live = Vec::with_capacity(members.len());
            for &index in members {
                let idx = usize::try_from(index).map_err(|_| malformed("tuple member overflow"))?;
                if exact.get(idx).copied().unwrap_or(false) {
                    return Err(unsupported("tuple member cannot reference (exact)"));
                }
                let Some(id) = prior.get(idx).copied().flatten() else {
                    return Err(malformed(format!("tuple member t{index} is out of range")));
                };
                live.push(id);
            }
            Ok(types.tuple(live))
        }
        AirType::Record(_) => Err(unsupported(
            "materializing record types requires a symbol interner",
        )),
    }
}

fn materialize_element(
    types: &mut TypeTable,
    element: &TypeElement,
    prior: &[Option<TypeId>],
    exact: &[bool],
) -> Result<TypeId, TypeCodecError> {
    match element {
        TypeElement::Bool => Ok(types.primitive(Primitive::Bool)),
        TypeElement::Width(width) => {
            let prim = if width.is_float() {
                Primitive::Float
            } else {
                Primitive::Int
            };
            Ok(types.sized_numeric(prim, *width))
        }
        TypeElement::Ref(index) => {
            let idx = usize::try_from(*index).map_err(|_| malformed("type ref overflow"))?;
            if exact.get(idx).copied().unwrap_or(false) {
                return Err(unsupported("tensor element cannot reference (exact)"));
            }
            prior
                .get(idx)
                .copied()
                .flatten()
                .ok_or_else(|| malformed(format!("type reference t{index} is out of range")))
        }
    }
}

fn materialize_dims(types: &mut TypeTable, dims: &[u64]) -> radix_types::IndexId {
    if dims.len() == 1 {
        return types.intern_index(IndexExpr::Literal(dims[0]));
    }
    let parts: Vec<_> = dims
        .iter()
        .map(|dim| types.intern_index(IndexExpr::Literal(*dim)))
        .collect();
    types.intern_index(IndexExpr::Tuple(parts))
}

#[cfg(test)]
#[path = "sexp_types_test.rs"]
mod tests;
