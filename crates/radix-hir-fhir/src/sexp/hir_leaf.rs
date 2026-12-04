use super::*;
use radix_hir::HirLiteral;
use radix_lexer::Span;
use radix_syntax::{JsonMember, JsonValue};

/// Encode a source byte span.
pub fn encode_span(span: Span) -> Sexp {
    node(
        "span",
        [encode_u64(span.start.into()), encode_u64(span.end.into())],
    )
}

/// Decode an ordered source byte span.
///
/// # Errors
/// Rejects malformed, overflowing, and reversed spans.
pub fn decode_span(value: &Sexp) -> Result<Span, HirArtifactError> {
    let args = children(value, "span", 2)?;
    let start = index_number(&args[0])?;
    let end = index_number(&args[1])?;
    if start > end {
        return Err(invalid("reversed span"));
    }
    Ok(Span { start, end })
}

fn encode_json(value: &JsonValue, interner: &Interner) -> Sexp {
    match value {
        JsonValue::Object(members) => node(
            "object",
            members.iter().map(|m| {
                node(
                    "member",
                    [
                        encode_span(m.key_span),
                        encode_symbol(m.key, interner),
                        encode_json(&m.value, interner),
                    ],
                )
            }),
        ),
        JsonValue::Array(values) => node("array", values.iter().map(|v| encode_json(v, interner))),
        JsonValue::String(s) => node("string", [encode_symbol(*s, interner)]),
        JsonValue::Int(n) => node("int", [encode_i128(i128::from(*n))]),
        JsonValue::Float(n) => node("float", [encode_f64(*n)]),
        JsonValue::Bool(b) => node("bool", [Sexp::Bool(*b)]),
        JsonValue::Null => node("null", []),
    }
}

fn decode_json(value: &Sexp, interner: &mut Interner) -> Result<JsonValue, HirArtifactError> {
    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("object", members) => JsonValue::Object(
            members
                .iter()
                .map(|m| {
                    let a = children(m, "member", 3)?;
                    Ok(JsonMember {
                        key_span: decode_span(&a[0])?,
                        key: decode_symbol(&a[1], interner)?,
                        value: decode_json(&a[2], interner)?,
                    })
                })
                .collect::<Result<_, HirArtifactError>>()?,
        ),
        ("array", values) => JsonValue::Array(
            values
                .iter()
                .map(|v| decode_json(v, interner))
                .collect::<Result<_, _>>()?,
        ),
        ("string", [s]) => JsonValue::String(decode_symbol(s, interner)?),
        ("int", [n]) => JsonValue::Int(
            i64::try_from(decode_i128(n)?).map_err(|_| invalid("json integer overflow"))?,
        ),
        ("float", [n]) => JsonValue::Float(decode_f64(n)?),
        ("bool", [Sexp::Bool(b)]) => JsonValue::Bool(*b),
        ("null", []) => JsonValue::Null,
        _ => return Err(invalid("unexpected json tag or arity")),
    })
}

/// Encode a HIR literal, preserving floating-point bits and interned text.
///
/// # Panics
/// Panics if a referenced symbol is absent from the interner.
pub fn encode_hir_literal(value: &HirLiteral, interner: &Interner) -> Sexp {
    match value {
        HirLiteral::Int(n) => node("int", [encode_u64(*n)]),
        HirLiteral::BigInt(n) => node("big-int", [Sexp::Str(n.to_string())]),
        HirLiteral::Infinity => node("infinity", []),
        HirLiteral::NaN => node("nan", []),
        HirLiteral::Float(n) => node("float", [encode_f64(*n)]),
        HirLiteral::FloatText { value, text } => node(
            "float-text",
            [encode_f64(*value), encode_symbol(*text, interner)],
        ),
        HirLiteral::String(s) => node("string", [encode_symbol(*s, interner)]),
        HirLiteral::Ascii(s) => node("ascii", [encode_symbol(*s, interner)]),
        HirLiteral::Bytes(s) => node("bytes", [encode_symbol(*s, interner)]),
        HirLiteral::JsonValue(v) => node("json", [encode_json(v, interner)]),
        HirLiteral::Regex(s, flags) => node(
            "regex",
            [
                encode_symbol(*s, interner),
                flags.map_or(Sexp::Nil, |s| encode_symbol(s, interner)),
            ],
        ),
        HirLiteral::Bool(b) => node("bool", [Sexp::Bool(*b)]),
        HirLiteral::Nil => node("nil", []),
    }
}

/// Decode a HIR literal, interning text in the destination table.
///
/// # Errors
/// Rejects malformed tags, arities, and payloads.
pub fn decode_hir_literal(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<HirLiteral, HirArtifactError> {
    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("int", [n]) => HirLiteral::Int(decode_u64(n)?),
        ("big-int", [Sexp::Str(n)]) => HirLiteral::BigInt(n.clone().into_boxed_str()),
        ("infinity", []) => HirLiteral::Infinity,
        ("nan", []) => HirLiteral::NaN,
        ("float", [n]) => HirLiteral::Float(decode_f64(n)?),
        ("float-text", [n, s]) => HirLiteral::FloatText {
            value: decode_f64(n)?,
            text: decode_symbol(s, interner)?,
        },
        ("string", [s]) => HirLiteral::String(decode_symbol(s, interner)?),
        ("ascii", [s]) => HirLiteral::Ascii(decode_symbol(s, interner)?),
        ("bytes", [s]) => HirLiteral::Bytes(decode_symbol(s, interner)?),
        ("json", [v]) => HirLiteral::JsonValue(decode_json(v, interner)?),
        ("regex", [s, flags]) => HirLiteral::Regex(
            decode_symbol(s, interner)?,
            if matches!(flags, Sexp::Nil) {
                None
            } else {
                Some(decode_symbol(flags, interner)?)
            },
        ),
        ("bool", [Sexp::Bool(b)]) => HirLiteral::Bool(*b),
        ("nil", []) => HirLiteral::Nil,
        _ => return Err(invalid("unexpected literal tag or arity")),
    })
}

fn encode_binding(
    binding: &(DefId, Symbol),
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "binding",
        [
            encode_def_id(binding.0)?,
            encode_symbol(binding.1, interner),
        ],
    ))
}

fn decode_binding(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<(DefId, Symbol), HirArtifactError> {
    let args = children(value, "binding", 2)?;
    Ok((decode_def_id(&args[0])?, decode_symbol(&args[1], interner)?))
}

/// Encode a HIR pattern and its nested patterns.
///
/// # Errors
/// Rejects invalid definition identities.
///
/// # Panics
/// Panics if a referenced symbol is absent from the interner.
pub fn encode_hir_pattern(
    value: &radix_hir::HirPattern,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    use radix_hir::{HirPattern as P, HirPatternFamily as F};
    let optional_binding = |v: &Option<(DefId, Symbol)>| -> Result<Sexp, HirArtifactError> {
        v.as_ref()
            .map_or(Ok(Sexp::Nil), |v| encode_binding(v, interner))
    };
    Ok(match value {
        P::Wildcard => node("wildcard", []),
        P::Binding(def, name) => encode_binding(&(*def, *name), interner)?,
        P::Alias(def, name, pattern) => node(
            "alias",
            [
                encode_def_id(*def)?,
                encode_symbol(*name, interner),
                encode_hir_pattern(pattern, interner)?,
            ],
        ),
        P::Variant(def, patterns) => node(
            "variant",
            std::iter::once(encode_def_id(*def)?).chain(
                patterns
                    .iter()
                    .map(|p| encode_hir_pattern(p, interner))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        ),
        P::TypeTest {
            ty,
            candidate,
            binding,
        } => node(
            "type-test",
            [
                encode_u64(ty.0.into()),
                candidate.map_or(Ok(Sexp::Nil), encode_def_id)?,
                optional_binding(binding)?,
            ],
        ),
        P::Family {
            family,
            binding,
            resolved,
        } => node(
            "family",
            [
                Sexp::Symbol(
                    match family {
                        F::Record => "record",
                        F::Tensor => "tensor",
                    }
                    .into(),
                ),
                optional_binding(binding)?,
                resolved.map_or(Sexp::Nil, |ty| encode_u64(ty.0.into())),
            ],
        ),
        P::Or(patterns) => node(
            "or",
            patterns
                .iter()
                .map(|p| encode_hir_pattern(p, interner))
                .collect::<Result<Vec<_>, _>>()?,
        ),
        P::Literal(literal) => node("literal", [encode_hir_literal(literal, interner)]),
        P::NegatedLiteral(literal) => {
            node("negated-literal", [encode_hir_literal(literal, interner)])
        }
    })
}

/// Decode a pattern against the rebuilt type table, preserving arena slots.
///
/// # Errors
/// Rejects malformed nodes and type references outside the table.
pub fn decode_hir_pattern(
    value: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
) -> Result<radix_hir::HirPattern, HirArtifactError> {
    use radix_hir::{HirPattern as P, HirPatternFamily as F};
    let ty = |v: &Sexp| -> Result<TypeId, HirArtifactError> {
        let id = TypeId(index_number(v)?);
        if id.0 as usize >= types.type_count() {
            return Err(invalid("pattern type outside table"));
        }
        Ok(id)
    };
    fn optional_binding(
        v: &Sexp,
        interner: &mut Interner,
    ) -> Result<Option<(DefId, Symbol)>, HirArtifactError> {
        if matches!(v, Sexp::Nil) {
            Ok(None)
        } else {
            Ok(Some(decode_binding(v, interner)?))
        }
    }
    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("wildcard", []) => P::Wildcard,
        ("binding", [_, _]) => {
            let (d, s) = decode_binding(value, interner)?;
            P::Binding(d, s)
        }
        ("alias", [def, name, pattern]) => P::Alias(
            decode_def_id(def)?,
            decode_symbol(name, interner)?,
            Box::new(decode_hir_pattern(pattern, interner, types)?),
        ),
        ("variant", [def, patterns @ ..]) => P::Variant(
            decode_def_id(def)?,
            patterns
                .iter()
                .map(|p| decode_hir_pattern(p, interner, types))
                .collect::<Result<_, _>>()?,
        ),
        ("type-test", [t, candidate, binding]) => P::TypeTest {
            ty: ty(t)?,
            candidate: if matches!(candidate, Sexp::Nil) {
                None
            } else {
                Some(decode_def_id(candidate)?)
            },
            binding: optional_binding(binding, interner)?,
        },
        ("family", [Sexp::Symbol(family), binding, resolved]) => P::Family {
            family: match family.as_str() {
                "record" => F::Record,
                "tensor" => F::Tensor,
                _ => return Err(invalid("unknown pattern family")),
            },
            binding: optional_binding(binding, interner)?,
            resolved: if matches!(resolved, Sexp::Nil) {
                None
            } else {
                Some(ty(resolved)?)
            },
        },
        ("or", patterns) => P::Or(
            patterns
                .iter()
                .map(|p| decode_hir_pattern(p, interner, types))
                .collect::<Result<_, _>>()?,
        ),
        ("literal", [literal]) => P::Literal(decode_hir_literal(literal, interner)?),
        ("negated-literal", [literal]) => P::NegatedLiteral(decode_hir_literal(literal, interner)?),
        _ => return Err(invalid("unexpected pattern tag or arity")),
    })
}
