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

/// Encode the authored math constant behind a decimal literal by its name.
fn encode_math_atom(atom: radix_lexer::MathAtom) -> Sexp {
    match atom {
        radix_lexer::MathAtom::Pi => node("pi", []),
    }
}

/// Decode an authored math constant.
///
/// # Errors
/// Rejects any node other than `(pi)`.
fn decode_math_atom(value: &Sexp) -> Result<radix_lexer::MathAtom, HirArtifactError> {
    children(value, "pi", 0)?;
    Ok(radix_lexer::MathAtom::Pi)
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
        HirLiteral::IntText { value, text } => node(
            "int-text",
            [encode_u64(*value), encode_symbol(*text, interner)],
        ),
        HirLiteral::BigInt(n) => node("big-int", [Sexp::Str(n.to_string())]),
        HirLiteral::Infinity => node("infinity", []),
        HirLiteral::NaN => node("nan", []),
        HirLiteral::Float(n) => node("float", [encode_f64(*n)]),
        HirLiteral::FloatText {
            value,
            text,
            atom: None,
        } => node(
            "float-text",
            [encode_f64(*value), encode_symbol(*text, interner)],
        ),
        HirLiteral::FloatText {
            value,
            text,
            atom: Some(atom),
        } => node(
            "math-atom",
            [
                encode_f64(*value),
                encode_symbol(*text, interner),
                encode_math_atom(*atom),
            ],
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
        ("int-text", [n, s]) => HirLiteral::IntText {
            value: decode_u64(n)?,
            text: decode_symbol(s, interner)?,
        },
        ("big-int", [Sexp::Str(n)]) => HirLiteral::BigInt(n.clone().into_boxed_str()),
        ("infinity", []) => HirLiteral::Infinity,
        ("nan", []) => HirLiteral::NaN,
        ("float", [n]) => HirLiteral::Float(decode_f64(n)?),
        ("float-text", [n, s]) => HirLiteral::FloatText {
            value: decode_f64(n)?,
            text: decode_symbol(s, interner)?,
            atom: None,
        },
        ("math-atom", [n, s, a]) => HirLiteral::FloatText {
            value: decode_f64(n)?,
            text: decode_symbol(s, interner)?,
            atom: Some(decode_math_atom(a)?),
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

/// Encode a HIR generic parameter, including its source policy-domain spelling.
///
/// # Errors
/// Rejects invalid definition identities.
///
/// # Panics
/// Panics if a referenced symbol is absent from the interner.
pub fn encode_hir_type_param(
    value: &radix_hir::HirTypeParam,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    use radix_hir::HirTypeParamDomain as D;
    let domain = match &value.domain {
        None => Sexp::Nil,
        Some(D::Named { enum_name, members }) => node(
            "named",
            [
                encode_symbol(*enum_name, interner),
                node(
                    "members",
                    members.iter().map(|s| encode_symbol(*s, interner)),
                ),
            ],
        ),
        Some(D::Members(members)) => node(
            "members",
            members.iter().map(|s| encode_symbol(*s, interner)),
        ),
    };
    Ok(node(
        "type-param",
        [
            encode_def_id(value.def_id)?,
            encode_span(value.span),
            encode_generic_param_descriptor(&value.descriptor(), interner)?,
            domain,
        ],
    ))
}

/// Decode a HIR generic parameter against the reconstructed type table.
///
/// # Errors
/// Rejects malformed nodes and type references outside the table.
pub fn decode_hir_type_param(
    value: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
) -> Result<radix_hir::HirTypeParam, HirArtifactError> {
    use radix_hir::{HirTypeParam, HirTypeParamConstraint as C, HirTypeParamDomain as D};
    use radix_syntax::GenericParamKind;
    use radix_types::GenericParamSort;
    let a = children(value, "type-param", 4)?;
    let descriptor = decode_generic_param_descriptor(&a[2], interner)?;
    let valid_ty = |ty: TypeId| {
        if (ty.0 as usize) < types.type_count() {
            Ok(())
        } else {
            Err(invalid("parameter type outside table"))
        }
    };
    let constraint = match descriptor.constraint {
        TypeParamConstraint::Any => C::Any,
        TypeParamConstraint::OneOf(v) => {
            for ty in &v {
                valid_ty(*ty)?;
            }
            C::OneOf(v)
        }
        TypeParamConstraint::Implements(v) => {
            for c in &v {
                for ty in &c.args {
                    valid_ty(*ty)?;
                }
            }
            C::Implements(v)
        }
        TypeParamConstraint::Float => C::Float,
        TypeParamConstraint::Signed => C::Signed,
        TypeParamConstraint::Unsigned => C::Unsigned,
        TypeParamConstraint::Bits => C::Bits,
        TypeParamConstraint::Word => C::Word,
        TypeParamConstraint::Page => C::Page,
        TypeParamConstraint::Decimal => C::Decimal,
    };
    if let Some(default) = &descriptor.default {
        if !matches!(
            (descriptor.sort, default),
            (GenericParamSort::Type, SemanticGenericParamDefault::Type(_))
                | (GenericParamSort::Size, SemanticGenericParamDefault::Size(_))
                | (
                    GenericParamSort::Policy,
                    SemanticGenericParamDefault::PolicyName(_)
                )
                | (
                    GenericParamSort::Policy,
                    SemanticGenericParamDefault::Policy(_)
                )
        ) {
            return Err(invalid("parameter default sort mismatch"));
        }
    }
    if descriptor.sort != GenericParamSort::Policy && descriptor.domain.is_some() {
        return Err(invalid("domain on non-policy parameter"));
    }
    if let Some(SemanticGenericParamDefault::Type(ty)) = &descriptor.default {
        valid_ty(*ty)?;
    }
    fn members(value: &Sexp, interner: &mut Interner) -> Result<Vec<Symbol>, HirArtifactError> {
        let (tag, args) = index_tag(value)?;
        if tag != "members" {
            return Err(invalid("expected domain members"));
        }
        args.iter().map(|v| decode_symbol(v, interner)).collect()
    }
    let domain = if matches!(a[3], Sexp::Nil) {
        None
    } else {
        let (tag, args) = index_tag(&a[3])?;
        Some(match (tag, args) {
            ("named", [name, values]) => D::Named {
                enum_name: decode_symbol(name, interner)?,
                members: members(values, interner)?,
            },
            ("members", _) => D::Members(members(&a[3], interner)?),
            _ => return Err(invalid("unexpected parameter domain tag or arity")),
        })
    };
    let projected = domain.as_ref().map(|d| match d {
        D::Named { members, .. } | D::Members(members) => members,
    });
    if descriptor.domain.as_ref().map(|d| &d.members) != projected {
        return Err(invalid("parameter domain mismatch"));
    }
    Ok(HirTypeParam {
        def_id: decode_def_id(&a[0])?,
        kind: match descriptor.sort {
            GenericParamSort::Type => GenericParamKind::Type,
            GenericParamSort::Size => GenericParamKind::Size,
            GenericParamSort::Policy => GenericParamKind::Policy,
        },
        name: descriptor.name,
        span: decode_span(&a[1])?,
        constraint,
        default: descriptor.default,
        domain,
    })
}

/// Encode an import declaration and its ordered bindings.
///
/// # Errors
/// Rejects invalid definition identities.
///
/// # Panics
/// Panics if a referenced symbol is absent from the interner.
pub fn encode_hir_import(
    value: &radix_hir::HirImport,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    use radix_syntax::Visibility;
    let items = value
        .items
        .iter()
        .map(|item| {
            Ok(node(
                "import-item",
                [
                    encode_def_id(item.def_id)?,
                    encode_symbol(item.name, interner),
                    item.alias.map_or(Sexp::Nil, |s| encode_symbol(s, interner)),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    Ok(node(
        "import",
        [
            encode_symbol(value.path, interner),
            node(
                match value.visibility {
                    Visibility::Private => "private",
                    Visibility::Public => "public",
                },
                [],
            ),
            node("items", items),
            Sexp::Bool(value.selective),
            value
                .target
                .map_or(Sexp::Nil, |s| encode_symbol(s, interner)),
        ],
    ))
}

/// Decode an import declaration into the destination symbol table.
///
/// # Errors
/// Rejects malformed nodes and invalid definition identities.
pub fn decode_hir_import(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<radix_hir::HirImport, HirArtifactError> {
    use radix_syntax::Visibility;
    let a = children(value, "import", 5)?;
    let path = decode_symbol(&a[0], interner)?;
    let visibility = match index_tag(&a[1])? {
        ("private", []) => Visibility::Private,
        ("public", []) => Visibility::Public,
        _ => return Err(invalid("unexpected visibility tag or arity")),
    };
    let (tag, items) = index_tag(&a[2])?;
    if tag != "items" {
        return Err(invalid("expected import items"));
    }
    let items = items
        .iter()
        .map(|item| {
            let a = children(item, "import-item", 3)?;
            Ok(radix_hir::HirImportItem {
                def_id: decode_def_id(&a[0])?,
                name: decode_symbol(&a[1], interner)?,
                alias: if matches!(a[2], Sexp::Nil) {
                    None
                } else {
                    Some(decode_symbol(&a[2], interner)?)
                },
            })
        })
        .collect::<Result<_, HirArtifactError>>()?;
    let selective = match a[3] {
        Sexp::Bool(b) => b,
        _ => return Err(invalid("expected selective boolean")),
    };
    let target = if matches!(a[4], Sexp::Nil) {
        None
    } else {
        Some(decode_symbol(&a[4], interner)?)
    };
    Ok(radix_hir::HirImport {
        path,
        visibility,
        items,
        selective,
        target,
    })
}

/// Encode a schema and its ordered column metadata.
///
/// # Panics
/// Panics if a referenced symbol is absent from the interner.
pub fn encode_hir_schema(value: &radix_hir::HirSchema, interner: &Interner) -> Sexp {
    node(
        "schema",
        [
            encode_symbol(value.name, interner),
            node(
                "columns",
                value.columns.iter().map(|c| {
                    node(
                        "column",
                        [
                            encode_symbol(c.name, interner),
                            encode_symbol(c.source, interner),
                            encode_u64(c.ty.0.into()),
                            Sexp::Bool(c.nullable),
                            encode_u64(c.order.into()),
                        ],
                    )
                }),
            ),
        ],
    )
}

/// Decode a schema against the reconstructed symbol and type tables.
///
/// # Errors
/// Rejects malformed nodes, overflowing indices, and out-of-table types.
pub fn decode_hir_schema(
    value: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
) -> Result<radix_hir::HirSchema, HirArtifactError> {
    let a = children(value, "schema", 2)?;
    let name = decode_symbol(&a[0], interner)?;
    let (tag, columns) = index_tag(&a[1])?;
    if tag != "columns" {
        return Err(invalid("expected schema columns"));
    }
    let columns = columns
        .iter()
        .map(|column| {
            let c = children(column, "column", 5)?;
            let ty = TypeId(index_number(&c[2])?);
            if ty.0 as usize >= types.type_count() {
                return Err(invalid("schema type outside table"));
            }
            let nullable = match c[3] {
                Sexp::Bool(b) => b,
                _ => return Err(invalid("expected nullable boolean")),
            };
            Ok(radix_hir::HirSchemaColumn {
                name: decode_symbol(&c[0], interner)?,
                source: decode_symbol(&c[1], interner)?,
                ty,
                nullable,
                order: index_number(&c[4])?,
            })
        })
        .collect::<Result<_, HirArtifactError>>()?;
    Ok(radix_hir::HirSchema { name, columns })
}

/// Encode a type alias and its ordered generic parameters.
///
/// # Errors
/// Rejects invalid definition identities in parameters.
///
/// # Panics
/// Panics if a referenced symbol is absent from the interner.
pub fn encode_hir_type_alias(
    value: &radix_hir::HirTypeAlias,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    let params = value
        .type_params
        .iter()
        .map(|p| encode_hir_type_param(p, interner))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(node(
        "type-alias",
        [
            encode_symbol(value.name, interner),
            node("type-params", params),
            encode_u64(value.ty.0.into()),
        ],
    ))
}

/// Decode a type alias against the reconstructed symbol and type tables.
///
/// # Errors
/// Rejects malformed nodes and types outside the table.
pub fn decode_hir_type_alias(
    value: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
) -> Result<radix_hir::HirTypeAlias, HirArtifactError> {
    let a = children(value, "type-alias", 3)?;
    let name = decode_symbol(&a[0], interner)?;
    let (tag, params) = index_tag(&a[1])?;
    if tag != "type-params" {
        return Err(invalid("expected type parameters"));
    }
    let type_params = params
        .iter()
        .map(|p| decode_hir_type_param(p, interner, types))
        .collect::<Result<_, _>>()?;
    let ty = TypeId(index_number(&a[2])?);
    if ty.0 as usize >= types.type_count() {
        return Err(invalid("alias type outside table"));
    }
    Ok(radix_hir::HirTypeAlias {
        name,
        type_params,
        ty,
    })
}

/// Encode normalized annotation metadata, delegating expression payloads to the caller.
/// Raw token arguments are intentionally omitted.
///
/// # Errors
/// Rejects invalid definition identities and expression encoding errors.
///
/// # Panics
/// Panics if a referenced symbol is absent from the interner.
pub fn encode_hir_annotation(
    value: &radix_hir::HirAnnotation,
    interner: &Interner,
    encode_expr: &impl Fn(&radix_hir::HirExpression) -> Result<Sexp, HirArtifactError>,
) -> Result<Sexp, HirArtifactError> {
    use radix_hir::HirAnnotationValue as V;
    let fields = value
        .fields
        .iter()
        .map(|field| {
            let payload = match &field.value {
                V::Expr(expr) => node("expr", [encode_expr(expr)?]),
                V::Type(ty) => node("type", [encode_u64(ty.0.into())]),
                V::Symbol(s) => node("symbol", [encode_symbol(*s, interner)]),
                V::String(s) => node("string", [encode_symbol(*s, interner)]),
                V::Bool(b) => node("bool", [Sexp::Bool(*b)]),
                V::Int(n) => node("int", [encode_i128(i128::from(*n))]),
                V::Float(n) => node("float", [encode_f64(*n)]),
                V::Nil => node("nil", []),
            };
            Ok(node(
                "field",
                [
                    encode_symbol(field.name, interner),
                    payload,
                    encode_span(field.span),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    Ok(node(
        "annotation",
        [
            encode_symbol(value.family, interner),
            node("fields", fields),
            Sexp::Bool(value.has_unpromoted_args),
            Sexp::Bool(value.brace_authored),
            value.contract_id.map_or(Ok(Sexp::Nil), encode_def_id)?,
            encode_span(value.span),
        ],
    ))
}

/// Decode normalized annotation metadata into rebuilt symbol and type tables.
///
/// # Errors
/// Rejects malformed nodes, invalid identities, out-of-table types and expression errors.
pub fn decode_hir_annotation(
    value: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
    decode_expr: &impl Fn(&Sexp, &mut Interner) -> Result<radix_hir::HirExpression, HirArtifactError>,
) -> Result<radix_hir::HirAnnotation, HirArtifactError> {
    use radix_hir::{HirAnnotation, HirAnnotationField, HirAnnotationValue as V};
    let a = children(value, "annotation", 6)?;
    let family = decode_symbol(&a[0], interner)?;
    let (tag, fields) = index_tag(&a[1])?;
    if tag != "fields" {
        return Err(invalid("expected annotation fields"));
    }
    let fields = fields
        .iter()
        .map(|field| {
            let f = children(field, "field", 3)?;
            let name = decode_symbol(&f[0], interner)?;
            let payload = match index_tag(&f[1])? {
                ("expr", [expr]) => V::Expr(Box::new(decode_expr(expr, interner)?)),
                ("type", [ty]) => {
                    let ty = TypeId(index_number(ty)?);
                    if ty.0 as usize >= types.type_count() {
                        return Err(invalid("annotation type outside table"));
                    }
                    V::Type(ty)
                }
                ("symbol", [s]) => V::Symbol(decode_symbol(s, interner)?),
                ("string", [s]) => V::String(decode_symbol(s, interner)?),
                ("bool", [Sexp::Bool(b)]) => V::Bool(*b),
                ("int", [n]) => V::Int(
                    i64::try_from(decode_i128(n)?)
                        .map_err(|_| invalid("annotation integer overflow"))?,
                ),
                ("float", [n]) => V::Float(decode_f64(n)?),
                ("nil", []) => V::Nil,
                _ => return Err(invalid("unexpected annotation value tag or arity")),
            };
            Ok(HirAnnotationField {
                name,
                value: payload,
                span: decode_span(&f[2])?,
            })
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    let boolean = |v: &Sexp| match v {
        Sexp::Bool(b) => Ok(*b),
        _ => Err(invalid("expected annotation boolean")),
    };
    Ok(HirAnnotation {
        family,
        fields,
        raw_args: Vec::new(),
        has_unpromoted_args: boolean(&a[2])?,
        brace_authored: boolean(&a[3])?,
        contract_id: if matches!(a[4], Sexp::Nil) {
            None
        } else {
            Some(decode_def_id(&a[4])?)
        },
        span: decode_span(&a[5])?,
    })
}

/// Encode an enum declaration and its ordered common and variant fields.
///
/// # Errors
/// Rejects invalid definition identities.
///
/// # Panics
/// Panics if a referenced symbol is absent from the interner.
pub fn encode_hir_enum(
    value: &radix_hir::HirEnum,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    fn field(value: &radix_hir::HirVariantField, interner: &Interner) -> Sexp {
        node(
            "variant-field",
            [
                encode_symbol(value.name, interner),
                encode_u64(value.ty.0.into()),
                encode_span(value.span),
            ],
        )
    }
    let params = value
        .type_params
        .iter()
        .map(|p| encode_hir_type_param(p, interner))
        .collect::<Result<Vec<_>, _>>()?;
    let variants = value
        .variants
        .iter()
        .map(|v| {
            Ok(node(
                "variant",
                [
                    encode_def_id(v.def_id)?,
                    encode_symbol(v.name, interner),
                    node("fields", v.fields.iter().map(|f| field(f, interner))),
                    encode_span(v.span),
                ],
            ))
        })
        .collect::<Result<Vec<_>, HirArtifactError>>()?;
    Ok(node(
        "enum",
        [
            encode_symbol(value.name, interner),
            node("type-params", params),
            node(
                "common-fields",
                value.commune_fields.iter().map(|f| field(f, interner)),
            ),
            node("variants", variants),
        ],
    ))
}

/// Decode an enum declaration against the reconstructed tables.
///
/// # Errors
/// Rejects malformed nodes, invalid definition identities, and out-of-table types.
pub fn decode_hir_enum(
    value: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
) -> Result<radix_hir::HirEnum, HirArtifactError> {
    fn fields(
        value: &Sexp,
        expected: &str,
        interner: &mut Interner,
        types: &radix_types::TypeTable,
    ) -> Result<Vec<radix_hir::HirVariantField>, HirArtifactError> {
        let (tag, values) = index_tag(value)?;
        if tag != expected {
            return Err(invalid("expected variant fields"));
        }
        values
            .iter()
            .map(|v| {
                let a = children(v, "variant-field", 3)?;
                let ty = TypeId(index_number(&a[1])?);
                if ty.0 as usize >= types.type_count() {
                    return Err(invalid("variant field type outside table"));
                }
                Ok(radix_hir::HirVariantField {
                    name: decode_symbol(&a[0], interner)?,
                    ty,
                    span: decode_span(&a[2])?,
                })
            })
            .collect()
    }
    let a = children(value, "enum", 4)?;
    let name = decode_symbol(&a[0], interner)?;
    let (tag, params) = index_tag(&a[1])?;
    if tag != "type-params" {
        return Err(invalid("expected type parameters"));
    }
    let type_params = params
        .iter()
        .map(|p| decode_hir_type_param(p, interner, types))
        .collect::<Result<_, _>>()?;
    let commune_fields = fields(&a[2], "common-fields", interner, types)?;
    let (tag, variants) = index_tag(&a[3])?;
    if tag != "variants" {
        return Err(invalid("expected variants"));
    }
    let variants = variants
        .iter()
        .map(|v| {
            let v = children(v, "variant", 4)?;
            Ok(radix_hir::HirVariant {
                def_id: decode_def_id(&v[0])?,
                name: decode_symbol(&v[1], interner)?,
                fields: fields(&v[2], "fields", interner, types)?,
                span: decode_span(&v[3])?,
            })
        })
        .collect::<Result<_, HirArtifactError>>()?;
    Ok(radix_hir::HirEnum {
        name,
        type_params,
        commune_fields,
        variants,
    })
}

/// Encode a resolved conversion route, including ordered enum members.
///
/// # Errors
/// Rejects invalid definition identities.
///
/// # Panics
/// Panics if a referenced symbol is absent from the interner.
pub fn encode_hir_conversion_route(
    value: &radix_hir::HirConversionRoute,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    use radix_hir::{HirConversionRoute as R, HirEnumConversionRow as Row};
    Ok(match value {
        R::Function { def_id, failable } => node(
            "function-route",
            [encode_def_id(*def_id)?, Sexp::Bool(*failable)],
        ),
        R::Enum { row, members } => {
            let row = match row {
                Row::ToInt => "to-int",
                Row::FromInt => "from-int",
                Row::ToString => "to-string",
            };
            let members = members
                .iter()
                .map(|m| {
                    Ok(node(
                        "conversion-member",
                        [
                            encode_def_id(m.variant)?,
                            encode_symbol(m.name, interner),
                            match m.value {
                                Some(n) => node("some", [encode_i128(i128::from(n))]),
                                None => node("none", []),
                            },
                        ],
                    ))
                })
                .collect::<Result<Vec<_>, HirArtifactError>>()?;
            node("enum-route", [node(row, []), node("members", members)])
        }
    })
}

/// Decode a resolved conversion route against the reconstructed symbol table.
///
/// # Errors
/// Rejects malformed routes, invalid definition identities and overflowing discriminants.
pub fn decode_hir_conversion_route(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<radix_hir::HirConversionRoute, HirArtifactError> {
    use radix_hir::{
        HirConversionRoute as R, HirEnumConversionMember, HirEnumConversionRow as Row,
    };
    let (tag, args) = index_tag(value)?;
    Ok(match (tag, args) {
        ("function-route", [def, Sexp::Bool(failable)]) => R::Function {
            def_id: decode_def_id(def)?,
            failable: *failable,
        },
        ("enum-route", [row, members]) => {
            let row = match index_tag(row)? {
                ("to-int", []) => Row::ToInt,
                ("from-int", []) => Row::FromInt,
                ("to-string", []) => Row::ToString,
                _ => return Err(invalid("unexpected conversion row")),
            };
            let (tag, members) = index_tag(members)?;
            if tag != "members" {
                return Err(invalid("expected conversion members"));
            }
            let members = members
                .iter()
                .map(|m| {
                    let a = children(m, "conversion-member", 3)?;
                    let value = match index_tag(&a[2])? {
                        ("none", []) => None,
                        ("some", [n]) => Some(
                            i64::try_from(decode_i128(n)?)
                                .map_err(|_| invalid("conversion discriminant overflow"))?,
                        ),
                        _ => return Err(invalid("unexpected conversion discriminant")),
                    };
                    Ok(HirEnumConversionMember {
                        variant: decode_def_id(&a[0])?,
                        name: decode_symbol(&a[1], interner)?,
                        value,
                    })
                })
                .collect::<Result<_, HirArtifactError>>()?;
            R::Enum { row, members }
        }
        _ => return Err(invalid("unexpected conversion route tag or arity")),
    })
}
