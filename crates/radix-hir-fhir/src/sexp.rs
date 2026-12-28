//! Exact S-expression primitives shared by the HIR text codec.
//!
//! These helpers encode semantic leaves and validated type-table snapshots.

use radix_lexer::{Interner, Symbol};
use radix_sexp::sexp::Sexp;
use radix_types::{
    AppliedArg, BitsWidth, CLOSURE_LIFT_DEF_ID_BASE, COMPANION_DEF_ID_FLAG, ContractRef, DefId,
    FuncSig, GenericParamDescriptor, GenericPolicyArg, HIR_SYNTHETIC_DEF_ID_BASE, IndexId,
    NumericWidth, PACKAGE_MIR_SYNTHETIC_DEF_BASE, PROVIDER_DEF_ID_BASE, ParamType, PolicyDomain,
    PolicyDomainKind, SemanticGenericParamDefault, Type, TypeId, TypeParamConstraint,
    USER_DEF_ID_BASE, policy_inference::PolicyVar,
};

use crate::HirArtifactError;

fn invalid(detail: &str) -> HirArtifactError {
    HirArtifactError::MalformedSnapshot {
        kind: "sexp",
        detail: detail.to_owned(),
    }
}

/// Parse a single S-expression with the bounded handroll reader.
///
/// # Errors
/// Rejects malformed, inexact, too-deep, or trailing input as an artifact error.
pub fn parse_text(text: &str) -> Result<Sexp, HirArtifactError> {
    radix_sexp::sexp::parse(text).map_err(|error| invalid(&error.to_string()))
}

/// Construct a tagged node with ordered children.
pub fn node(tag: &str, children: impl IntoIterator<Item = Sexp>) -> Sexp {
    Sexp::List(
        std::iter::once(Sexp::Symbol(tag.to_owned()))
            .chain(children)
            .collect(),
    )
}

/// Extract the children of a node with the specified tag and arity.
///
/// # Errors
/// Rejects non-lists, unknown tags, and incorrect arity.
pub fn children<'a>(
    value: &'a Sexp,
    tag: &str,
    arity: usize,
) -> Result<&'a [Sexp], HirArtifactError> {
    match value {
        Sexp::List(items)
            if items.len().checked_sub(1) == Some(arity)
                && matches!(items.first(), Some(Sexp::Symbol(actual)) if actual == tag) =>
        {
            Ok(&items[1..])
        }
        _ => Err(invalid("unexpected node tag or arity")),
    }
}

/// Encode an exact signed integer (including positive values that fit u64).
pub fn encode_i128(value: i128) -> Sexp {
    Sexp::Int(value)
}

/// Decode an exact signed integer atom.
///
/// # Errors
/// Rejects any other atom, including unsigned and floating-point atoms.
pub fn decode_i128(value: &Sexp) -> Result<i128, HirArtifactError> {
    match value {
        Sexp::Int(n) => Ok(*n),
        _ => Err(invalid("expected signed integer")),
    }
}

/// Encode an unsigned integer.
pub fn encode_u64(value: u64) -> Sexp {
    Sexp::Uint(value)
}

/// Decode an unsigned integer atom.
///
/// # Errors
/// Rejects any other atom.
pub fn decode_u64(value: &Sexp) -> Result<u64, HirArtifactError> {
    match value {
        Sexp::Uint(n) => Ok(*n),
        _ => Err(invalid("expected unsigned integer")),
    }
}

/// Encode a floating-point value as its exact binary64 bits.
pub fn encode_f64(value: f64) -> Sexp {
    Sexp::List(vec![
        Sexp::Symbol("f64-bits".into()),
        Sexp::Uint(value.to_bits()),
    ])
}

/// Decode a binary64 bit-pattern node.
///
/// # Errors
/// Rejects a wrong tag, arity, or non-unsigned bit pattern.
pub fn decode_f64(value: &Sexp) -> Result<f64, HirArtifactError> {
    match value {
        Sexp::List(items) => match items.as_slice() {
            [Sexp::Symbol(tag), Sexp::Uint(bits)] if tag == "f64-bits" => Ok(f64::from_bits(*bits)),
            _ => Err(invalid("expected f64-bits node")),
        },
        _ => Err(invalid("expected f64-bits node")),
    }
}

/// Encode a symbol as its byte-exact interned text.
///
/// # Panics
/// Panics if `symbol` is not in `interner`.
pub fn encode_symbol(symbol: Symbol, interner: &Interner) -> Sexp {
    Sexp::Str(interner.resolve(symbol).to_owned())
}

/// Intern byte-exact symbol text into the destination table.
///
/// # Errors
/// Rejects non-string atoms.
pub fn decode_symbol(value: &Sexp, interner: &mut Interner) -> Result<Symbol, HirArtifactError> {
    match value {
        Sexp::Str(text) => Ok(interner.intern_raw(text)),
        _ => Err(invalid("expected symbol text")),
    }
}

fn band(raw: u32) -> Option<(&'static str, u32)> {
    match raw {
        0 | u32::MAX => None,
        1..USER_DEF_ID_BASE => Some(("builtin", 0)),
        USER_DEF_ID_BASE..HIR_SYNTHETIC_DEF_ID_BASE => Some(("user", USER_DEF_ID_BASE)),
        HIR_SYNTHETIC_DEF_ID_BASE..CLOSURE_LIFT_DEF_ID_BASE => {
            Some(("hir-synthetic", HIR_SYNTHETIC_DEF_ID_BASE))
        }
        CLOSURE_LIFT_DEF_ID_BASE..PACKAGE_MIR_SYNTHETIC_DEF_BASE => {
            Some(("closure-lift", CLOSURE_LIFT_DEF_ID_BASE))
        }
        PACKAGE_MIR_SYNTHETIC_DEF_BASE..PROVIDER_DEF_ID_BASE => {
            Some(("package-mir-synthetic", PACKAGE_MIR_SYNTHETIC_DEF_BASE))
        }
        PROVIDER_DEF_ID_BASE..COMPANION_DEF_ID_FLAG => Some(("provider", PROVIDER_DEF_ID_BASE)),
        _ => Some(("companion", COMPANION_DEF_ID_FLAG)),
    }
}

/// Encode an allocated definition as `(def band offset)`.
///
/// # Errors
/// Rejects zero and the invalid sentinel, neither of which names an allocated definition.
pub fn encode_def_id(id: DefId) -> Result<Sexp, HirArtifactError> {
    let (name, base) = band(id.0).ok_or_else(|| invalid("invalid definition id"))?;
    Ok(Sexp::List(vec![
        Sexp::Symbol("def".into()),
        Sexp::Symbol(name.into()),
        Sexp::Uint(u64::from(id.0 - base)),
    ]))
}

/// Decode a definition node, checking that its offset stays in the named band.
///
/// # Errors
/// Rejects unknown tags and bands, wrong arity, and out-of-band offsets.
pub fn decode_def_id(value: &Sexp) -> Result<DefId, HirArtifactError> {
    let Sexp::List(items) = value else {
        return Err(invalid("expected def node"));
    };
    let [Sexp::Symbol(tag), Sexp::Symbol(name), Sexp::Uint(offset)] = items.as_slice() else {
        return Err(invalid("expected def node"));
    };
    if tag != "def" {
        return Err(invalid("expected def node"));
    }
    let base: u32 = match name.as_str() {
        "builtin" => 0,
        "user" => USER_DEF_ID_BASE,
        "hir-synthetic" => HIR_SYNTHETIC_DEF_ID_BASE,
        "closure-lift" => CLOSURE_LIFT_DEF_ID_BASE,
        "package-mir-synthetic" => PACKAGE_MIR_SYNTHETIC_DEF_BASE,
        "provider" => PROVIDER_DEF_ID_BASE,
        "companion" => COMPANION_DEF_ID_FLAG,
        _ => return Err(invalid("unknown definition band")),
    };
    let raw = u32::try_from(*offset)
        .ok()
        .and_then(|n| base.checked_add(n))
        .ok_or_else(|| invalid("definition offset overflow"))?;
    if !matches!(band(raw), Some((actual, _)) if actual == name) {
        return Err(invalid("definition offset outside band"));
    }
    Ok(DefId(raw))
}

#[cfg(test)]
#[path = "sexp_test.rs"]
mod tests;

fn index_number(value: &Sexp) -> Result<u32, HirArtifactError> {
    u32::try_from(decode_u64(value)?).map_err(|_| invalid("index number overflow"))
}

fn index_tag(value: &Sexp) -> Result<(&str, &[Sexp]), HirArtifactError> {
    match value {
        Sexp::List(items) => match items.split_first() {
            Some((Sexp::Symbol(tag), rest)) => Ok((tag, rest)),
            _ => Err(invalid("expected tagged index node")),
        },
        _ => Err(invalid("expected tagged index node")),
    }
}

/// Encode an index expression, retaining arena offsets and symbol text.
///
/// # Errors
/// Rejects invalid definition identities in runtime extents.
pub fn encode_index(
    value: &radix_types::IndexExpr,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    use radix_types::IndexExpr as I;
    let n = |v: u32| encode_u64(u64::from(v));
    Ok(match value {
        I::Literal(v) => node("literal", [encode_u64(*v)]),
        I::Param(v) => node("param", [encode_symbol(*v, interner)]),
        I::Runtime(v) => node("runtime", [encode_runtime(v, interner)?]),
        I::LengthRange {
            min,
            max,
            inclusive,
        } => node(
            "length-range",
            [
                encode_u64(*min),
                max.map_or(Sexp::Nil, encode_u64),
                Sexp::Bool(*inclusive),
            ],
        ),
        I::Affine { base, offset } => node("affine", [n(base.0), encode_i128(*offset)]),
        I::Divide { numerator, divisor } => node("divide", [n(numerator.0), encode_u64(*divisor)]),
        I::Tuple(values) => node("tuple", values.iter().map(|v| n(v.0))),
        I::Infer(v) => node("infer", [n(v.0)]),
        I::Unspecified => node("unspecified", []),
        I::Add { lhs, rhs } => node("add", [n(lhs.0), n(rhs.0)]),
        I::Subtract { lhs, rhs } => node("subtract", [n(lhs.0), n(rhs.0)]),
        I::Scale { base, factor } => node("scale", [n(base.0), encode_u64(*factor)]),
    })
}

/// Decode an index expression. Arena references remain offsets in the source table;
/// callers must validate them against the reconstructed arena.
///
/// # Errors
/// Rejects unknown tags, wrong arity, and malformed atoms.
pub fn decode_index(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<radix_types::IndexExpr, HirArtifactError> {
    use radix_types::{IndexExpr as I, IndexId, IndexVar};
    let id = |v: &Sexp| index_number(v).map(IndexId);
    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("literal", [v]) => I::Literal(decode_u64(v)?),
        ("param", [v]) => I::Param(decode_symbol(v, interner)?),
        ("runtime", [v]) => I::Runtime(decode_runtime(v, interner)?),
        ("length-range", [min, max, Sexp::Bool(inclusive)]) => I::LengthRange {
            min: decode_u64(min)?,
            max: if matches!(max, Sexp::Nil) {
                None
            } else {
                Some(decode_u64(max)?)
            },
            inclusive: *inclusive,
        },
        ("affine", [base, offset]) => I::Affine {
            base: id(base)?,
            offset: decode_i128(offset)?,
        },
        ("divide", [numerator, divisor]) => I::Divide {
            numerator: id(numerator)?,
            divisor: decode_u64(divisor)?,
        },
        ("tuple", values) => I::Tuple(values.iter().map(id).collect::<Result<_, _>>()?),
        ("infer", [v]) => I::Infer(IndexVar(index_number(v)?)),
        ("unspecified", []) => I::Unspecified,
        ("add", [lhs, rhs]) => I::Add {
            lhs: id(lhs)?,
            rhs: id(rhs)?,
        },
        ("subtract", [lhs, rhs]) => I::Subtract {
            lhs: id(lhs)?,
            rhs: id(rhs)?,
        },
        ("scale", [base, factor]) => I::Scale {
            base: id(base)?,
            factor: decode_u64(factor)?,
        },
        _ => return Err(invalid("unexpected index tag or arity")),
    })
}

fn encode_runtime(
    value: &radix_types::RuntimeExtentId,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    use radix_types::RuntimeExtentId as R;
    let n = |v: u32| encode_u64(u64::from(v));
    Ok(match value {
        R::ScalarBinding(v) => node("scalar-binding", [encode_def_id(*v)?]),
        R::ScalarParameter { parameter } => node("scalar-parameter", [n(*parameter)]),
        R::TensorBindingAxis { binding, axis } => {
            node("tensor-binding-axis", [encode_def_id(*binding)?, n(*axis)])
        }
        R::TensorFieldAxis {
            binding,
            fields,
            axis,
        } => node(
            "tensor-field-axis",
            [
                encode_def_id(*binding)?,
                node("fields", fields.iter().map(|s| encode_symbol(*s, interner))),
                n(*axis),
            ],
        ),
        R::ScalarExpression { expression } => node("scalar-expression", [n(*expression)]),
        R::ExpressionAxis { expression, axis } => {
            node("expression-axis", [n(*expression), n(*axis)])
        }
        R::ExpressionFieldAxis {
            expression,
            fields,
            axis,
        } => node(
            "expression-field-axis",
            [
                n(*expression),
                node("fields", fields.iter().map(|s| encode_symbol(*s, interner))),
                n(*axis),
            ],
        ),
        R::CallArgumentAxis { argument, axis } => {
            node("call-argument-axis", [n(*argument), n(*axis)])
        }
        R::CallArgumentElementAxis { argument, axis } => {
            node("call-argument-element-axis", [n(*argument), n(*axis)])
        }
        R::CallArgumentFieldAxis {
            argument,
            fields,
            axis,
        } => node(
            "call-argument-field-axis",
            [
                n(*argument),
                node("fields", fields.iter().map(|s| encode_symbol(*s, interner))),
                n(*axis),
            ],
        ),
        R::FunctionParameterAxis { parameter, axis } => {
            node("function-parameter-axis", [n(*parameter), n(*axis)])
        }
        R::FunctionParameterFieldAxis {
            parameter,
            fields,
            axis,
        } => node(
            "function-parameter-field-axis",
            [
                n(*parameter),
                node("fields", fields.iter().map(|s| encode_symbol(*s, interner))),
                n(*axis),
            ],
        ),
        R::FunctionParameterElementAxis { parameter, axis } => {
            node("function-parameter-element-axis", [n(*parameter), n(*axis)])
        }
        R::TensorBindingElementAxis { binding, axis } => node(
            "tensor-binding-element-axis",
            [encode_def_id(*binding)?, n(*axis)],
        ),
    })
}

fn decode_runtime(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<radix_types::RuntimeExtentId, HirArtifactError> {
    use radix_types::RuntimeExtentId as R;
    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("scalar-binding", [v]) => R::ScalarBinding(decode_def_id(v)?),
        ("scalar-parameter", [v]) => R::ScalarParameter {
            parameter: index_number(v)?,
        },
        ("tensor-binding-axis", [v, axis]) => R::TensorBindingAxis {
            binding: decode_def_id(v)?,
            axis: index_number(axis)?,
        },
        ("tensor-field-axis", [v, fields, axis]) => R::TensorFieldAxis {
            binding: decode_def_id(v)?,
            fields: decode_fields(fields, interner)?,
            axis: index_number(axis)?,
        },
        ("scalar-expression", [v]) => R::ScalarExpression {
            expression: index_number(v)?,
        },
        ("expression-axis", [v, axis]) => R::ExpressionAxis {
            expression: index_number(v)?,
            axis: index_number(axis)?,
        },
        ("expression-field-axis", [v, fields, axis]) => R::ExpressionFieldAxis {
            expression: index_number(v)?,
            fields: decode_fields(fields, interner)?,
            axis: index_number(axis)?,
        },
        ("call-argument-axis", [v, axis]) => R::CallArgumentAxis {
            argument: index_number(v)?,
            axis: index_number(axis)?,
        },
        ("call-argument-element-axis", [v, axis]) => R::CallArgumentElementAxis {
            argument: index_number(v)?,
            axis: index_number(axis)?,
        },
        ("call-argument-field-axis", [v, fields, axis]) => R::CallArgumentFieldAxis {
            argument: index_number(v)?,
            fields: decode_fields(fields, interner)?,
            axis: index_number(axis)?,
        },
        ("function-parameter-axis", [v, axis]) => R::FunctionParameterAxis {
            parameter: index_number(v)?,
            axis: index_number(axis)?,
        },
        ("function-parameter-field-axis", [v, fields, axis]) => R::FunctionParameterFieldAxis {
            parameter: index_number(v)?,
            fields: decode_fields(fields, interner)?,
            axis: index_number(axis)?,
        },
        ("function-parameter-element-axis", [v, axis]) => R::FunctionParameterElementAxis {
            parameter: index_number(v)?,
            axis: index_number(axis)?,
        },
        ("tensor-binding-element-axis", [v, axis]) => R::TensorBindingElementAxis {
            binding: decode_def_id(v)?,
            axis: index_number(axis)?,
        },
        _ => return Err(invalid("unexpected runtime extent tag or arity")),
    })
}

fn decode_fields(value: &Sexp, interner: &mut Interner) -> Result<Vec<Symbol>, HirArtifactError> {
    let (tag, fields) = index_tag(value)?;
    if tag != "fields" {
        return Err(invalid("expected fields node"));
    }
    fields
        .iter()
        .map(|field| decode_symbol(field, interner))
        .collect()
}

/// Encode record fields in bytewise symbol-text order, independent of symbol IDs
/// and hash-map iteration order. Type references remain source arena offsets.
///
/// # Panics
/// Panics if a field symbol is absent from `interner`.
pub fn encode_record_fields<'a>(
    fields: impl IntoIterator<Item = (&'a Symbol, &'a radix_types::TypeId)>,
    interner: &Interner,
) -> Sexp {
    let mut fields: Vec<_> = fields.into_iter().collect();
    fields.sort_unstable_by(|(a, _), (b, _)| interner.resolve(**a).cmp(interner.resolve(**b)));
    node(
        "record",
        fields.into_iter().map(|(name, ty)| {
            node(
                "field",
                [encode_symbol(*name, interner), encode_u64(u64::from(ty.0))],
            )
        }),
    )
}

/// Decode record fields, interning names in the destination interner.
///
/// # Errors
/// Rejects malformed fields, duplicate names, and type offsets outside u32.
/// The caller must validate offsets against the reconstructed type arena.
pub fn decode_record_fields(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<Vec<(Symbol, radix_types::TypeId)>, HirArtifactError> {
    let (tag, fields) = index_tag(value)?;
    if tag != "record" {
        return Err(invalid("expected record node"));
    }
    let mut seen = std::collections::HashSet::new();
    let mut result = Vec::with_capacity(fields.len());
    for field in fields {
        let args = children(field, "field", 2)?;
        let name = decode_symbol(&args[0], interner)?;
        if !seen.insert(name) {
            return Err(invalid("duplicate record field"));
        }
        result.push((name, radix_types::TypeId(index_number(&args[1])?)));
    }
    Ok(result)
}

/// Encode a resolved alias without conflating it with its target type.
///
/// # Errors
/// Rejects invalid definition identities.
pub fn encode_alias(def: DefId, target: radix_types::TypeId) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "alias",
        [encode_def_id(def)?, encode_u64(u64::from(target.0))],
    ))
}

/// Decode an alias identity and its source-arena target offset.
///
/// # Errors
/// Rejects malformed nodes and identities or offsets outside their representable range.
/// The caller must validate the target against the reconstructed type arena.
pub fn decode_alias(value: &Sexp) -> Result<(DefId, radix_types::TypeId), HirArtifactError> {
    let args = children(value, "alias", 2)?;
    Ok((
        decode_def_id(&args[0])?,
        radix_types::TypeId(index_number(&args[1])?),
    ))
}

mod generic;
mod leaf;
mod types;
mod width;

pub use generic::*;
pub use leaf::*;
pub use types::*;
pub use width::*;

/// Encode a snapshot envelope, retaining arena order and table metadata.
///
/// # Errors
/// Rejects types or indices containing invalid definition identities.
///
/// # Panics
/// Panics if a referenced symbol is absent from the interner.
pub fn encode_type_table_snapshot(
    snapshot: &radix_types::TypeTableSnapshot,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    encode_type_table_with_provenance(snapshot, interner, snapshot.authored_wide_int())
}

fn encode_type_table_with_provenance(
    snapshot: &radix_types::TypeTableSnapshot,
    interner: &Interner,
    authored_wide_int: Option<Option<radix_types::NumericWidth>>,
) -> Result<Sexp, HirArtifactError> {
    let indices = snapshot
        .indices()
        .iter()
        .map(|v| encode_index(v, interner))
        .collect::<Result<Vec<_>, _>>()?;
    let types = snapshot
        .types()
        .iter()
        .map(|v| encode_type(v, interner))
        .collect::<Result<Vec<_>, _>>()?;
    let mut fields = vec![
        node(
            "next-index-var",
            [encode_u64(u64::from(snapshot.next_index_var()))],
        ),
        node(
            "unspecified-shape",
            [snapshot
                .unspecified_shape()
                .map_or(Sexp::Nil, |v| encode_u64(u64::from(v.0)))],
        ),
        node("authored-bits", [encode_u64(snapshot.authored_bits())]),
        node(
            "authored-page-width",
            [Sexp::ShortBool(snapshot.authored_page_width())],
        ),
        node("indices", indices),
        node("types", types),
    ];
    if snapshot.first_over_128_int().is_some()
        && let Some(first) = snapshot.authored_over_128_int()
    {
        fields.push(node(
            "authored-over-128-int",
            [first.map_or(Sexp::Nil, encode_numeric_width)],
        ));
    }
    if let Some(first) = authored_wide_int {
        fields.push(node(
            "authored-wide-int",
            [first.map_or(Sexp::Nil, encode_numeric_width)],
        ));
    }
    if !snapshot.assoc_size_value_indices().is_empty() {
        let rows = snapshot
            .assoc_size_value_indices()
            .iter()
            .map(|(path, base, index)| {
                Ok(node(
                    "projection",
                    [
                        encode_def_id(*path)?,
                        encode_def_id(*base)?,
                        encode_u64(u64::from(index.0)),
                    ],
                ))
            })
            .collect::<Result<Vec<_>, HirArtifactError>>()?;
        fields.push(node("assoc-size-values", rows));
    }
    if !snapshot.forwarded_builtin_policy_words().is_empty() {
        fields.push(node(
            "forwarded-policy-words",
            snapshot
                .forwarded_builtin_policy_words()
                .iter()
                .map(|(id, words)| {
                    node(
                        "site",
                        [
                            encode_u64(u64::from(*id)),
                            node(
                                "words",
                                words.iter().map(|(word, keyword)| {
                                    node(
                                        "word",
                                        [
                                            Sexp::Str(word.clone()),
                                            Sexp::Str(keyword.canonical_key().to_owned()),
                                        ],
                                    )
                                }),
                            ),
                        ],
                    )
                }),
        ));
    }
    Ok(node("type-table", fields))
}

/// Decode and validate a complete type table, preserving source arena slots.
///
/// # Errors
/// Rejects malformed envelopes, invalid arena references and stale inference counters.
pub fn decode_type_table(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<radix_types::TypeTable, HirArtifactError> {
    use radix_types::{IndexExpr, TypeTable, TypeTableSnapshot};
    let (tag, args) = index_tag(value)?;
    if tag != "type-table" || !(6..=10).contains(&args.len()) {
        return Err(invalid("unexpected node tag or arity"));
    }
    let next = index_number(&children(&args[0], "next-index-var", 1)?[0])?;
    let shape = &children(&args[1], "unspecified-shape", 1)?[0];
    let shape = if matches!(shape, Sexp::Nil) {
        None
    } else {
        Some(IndexId(index_number(shape)?))
    };
    let bits = decode_u64(&children(&args[2], "authored-bits", 1)?[0])?;
    let page = match &children(&args[3], "authored-page-width", 1)?[0] {
        Sexp::ShortBool(value) => *value,
        _ => return Err(invalid("expected the #t/#f authored page width atom")),
    };
    let (tag, indices) = index_tag(&args[4])?;
    if tag != "indices" {
        return Err(invalid("expected indices node"));
    }
    let indices = indices
        .iter()
        .map(|v| decode_index(v, interner))
        .collect::<Result<Vec<_>, _>>()?;
    if indices
        .iter()
        .any(|v| matches!(v, IndexExpr::Infer(var) if var.0 >= next))
    {
        return Err(invalid("next index variable is not fresh"));
    }
    let (tag, types) = index_tag(&args[5])?;
    if tag != "types" {
        return Err(invalid("expected types node"));
    }
    let types = types
        .iter()
        .map(|v| decode_type(v, interner))
        .collect::<Result<Vec<_>, _>>()?;
    let mut snapshot = TypeTableSnapshot::from_parts(types, indices, shape, next, bits, page);
    let mut remaining = &args[6..];
    if let Some(provenance) = remaining.first()
        && let Ok([value]) = children(provenance, "authored-over-128-int", 1)
    {
        snapshot = snapshot.with_authored_over_128_int(read_optional_width(value)?);
        remaining = &remaining[1..];
    }
    if let Some(provenance) = remaining.first()
        && let Ok([value]) = children(provenance, "authored-wide-int", 1)
    {
        snapshot = snapshot.with_authored_wide_int(read_optional_width(value)?);
        remaining = &remaining[1..];
    }
    if let Some(projections) = remaining.first()
        && matches!(index_tag(projections), Ok(("assoc-size-values", _)))
    {
        let (_, rows) = index_tag(projections)?;
        let rows = rows
            .iter()
            .map(|row| {
                let row = children(row, "projection", 3)?;
                Ok((
                    decode_def_id(&row[0])?,
                    decode_def_id(&row[1])?,
                    IndexId(index_number(&row[2])?),
                ))
            })
            .collect::<Result<Vec<_>, HirArtifactError>>()?;
        snapshot = snapshot.with_assoc_size_value_indices(rows);
        remaining = &remaining[1..];
    }
    if let Some(policy_words) = remaining.first() {
        let (tag, sites) = index_tag(policy_words)?;
        if tag != "forwarded-policy-words" {
            return Err(invalid("unexpected type-table provenance"));
        }
        let mut maps = Vec::new();
        for site in sites {
            let site = children(site, "site", 2)?;
            let id = index_number(&site[0])?;
            if maps.iter().any(|(existing, _)| *existing == id) {
                return Err(invalid("duplicate policy site"));
            }
            let (tag, words) = index_tag(&site[1])?;
            if tag != "words" {
                return Err(invalid("expected policy words"));
            }
            let mut map = Vec::new();
            for word in words {
                let pair = children(word, "word", 2)?;
                let (Sexp::Str(authored), Sexp::Str(canonical)) = (&pair[0], &pair[1]) else {
                    return Err(invalid("expected policy word strings"));
                };
                let keyword = radix_lexer::KeywordId::from_canonical_key(canonical)
                    .ok_or_else(|| invalid("unknown canonical policy word"))?;
                if map.iter().any(|(existing, _)| existing == authored) {
                    return Err(invalid("duplicate policy word"));
                }
                map.push((authored.clone(), keyword));
            }
            maps.push((id, map));
        }
        snapshot = snapshot.with_forwarded_builtin_policy_words(maps);
        remaining = &remaining[1..];
    }
    if !remaining.is_empty() {
        return Err(invalid("unexpected type-table provenance"));
    }
    TypeTable::from_snapshot(snapshot).map_err(|detail| invalid(&detail))
}

fn read_optional_width(value: &Sexp) -> Result<Option<NumericWidth>, HirArtifactError> {
    match value {
        Sexp::Nil => Ok(None),
        _ => decode_numeric_width(value).map(Some),
    }
}

fn authored_wide_int_from_text(
    types: &radix_types::TypeTable,
    wire: &Sexp,
) -> Option<crate::AuthoredWideIntWire> {
    // A missing wire tag must not become a positive assertion about source provenance.
    index_tag(wire)
        .ok()
        .and_then(|(_, args)| args.last())
        .is_some_and(|last| children(last, "authored-wide-int", 1).is_ok())
        .then(|| crate::AuthoredWideIntWire {
            first: types.first_authored_wide_int(),
        })
}

mod hir_leaf;
pub use hir_leaf::*;

mod libraries;
pub use libraries::{decode_libraries, encode_libraries};

#[cfg(test)]
#[path = "sexp_libraries_test.rs"]
mod libraries_test;

mod metadata;
pub use metadata::{
    decode_deprecations, decode_display_tokens, encode_deprecations, encode_display_tokens,
};

#[cfg(test)]
#[path = "sexp_metadata_test.rs"]
mod metadata_test;

mod calls;
pub use calls::{decode_resolved_generic_calls, encode_resolved_generic_calls};

#[cfg(test)]
#[path = "sexp_calls_test.rs"]
mod calls_test;

mod gpu;
pub use gpu::{decode_gpu_builtins, encode_gpu_builtins};

mod facts;
pub use facts::{decode_function_facts, encode_function_facts};

#[cfg(test)]
#[path = "sexp_facts_test.rs"]
mod facts_test;

mod provenance;
pub use provenance::{decode_provenance, encode_provenance};

#[cfg(test)]
#[path = "sexp_provenance_test.rs"]
mod provenance_test;

mod shape;
pub use shape::{
    decode_contract_roles, decode_shape_obligations, encode_contract_roles,
    encode_shape_obligations,
};

#[cfg(test)]
#[path = "sexp_shape_test.rs"]
mod shape_test;

mod edge;
pub use edge::{decode_tensor_edge_policies, encode_tensor_edge_policies};

#[cfg(test)]
#[path = "sexp_edge_test.rs"]
mod edge_test;

mod hir_body;
pub use hir_body::{decode_hir_block, encode_hir_block};

#[cfg(test)]
#[path = "sexp_body_test.rs"]
mod body_test;

mod hir_expr;
mod hir_expr_call;
mod hir_expr_loop;
mod hir_expr_match;
mod hir_expr_ops;
mod hir_expr_places;
mod hir_expr_reduce;
mod hir_expr_scope;
pub use hir_expr::{decode_hir_expression, encode_hir_expression};
#[cfg(test)]
#[path = "sexp_expr_test.rs"]
mod expr_test;

pub use hir_expr_scope::{decode_param as decode_hir_param, encode_param as encode_hir_param};
mod hir_function;
pub use hir_function::{decode_hir_function, encode_hir_function};
mod hir_decl;
mod hir_module;
#[cfg(test)]
#[path = "sexp_module_tables_test.rs"]
mod module_tables_test;
pub use hir_module::{ModuleSideTables, decode_hir_module, encode_hir_module};
#[cfg(test)]
#[path = "sexp_module_test.rs"]
mod module_test;

mod envelope;
pub use envelope::{
    KernelNeutralFactsWire, KernelWideIntermediateWire, decode_sexp,
    decode_sexp_with_external_defs, decode_sexp_with_external_defs_and_kernel_facts,
    decode_sexp_with_kernel_facts, encode_bfab, encode_sexp, encode_sexp_compact,
};

mod canonical;
pub use canonical::{
    CANONICAL_FORMAT_VERSION, CanonicalHirDocument, CanonicalHirHeader, FEATURE_RATIONAL_V1,
    FEATURE_TARGETED_BREAK_V1, compute_required_feature_tags, compute_required_features,
    decode_canonical_bfab, decode_canonical_bfab_with_external_defs, decode_canonical_header_bfab,
    decode_canonical_header_sexp, decode_canonical_sexp, decode_canonical_sexp_with_external_defs,
    encode_canonical_bfab, encode_canonical_sexp, encode_canonical_sexp_compact,
};

mod format2;
pub use format2::{FORMAT2_MAJOR, FORMAT2_REVISION, encode_format2_sexp};

#[cfg(test)]
#[path = "sexp_envelope_test.rs"]
mod envelope_test;
