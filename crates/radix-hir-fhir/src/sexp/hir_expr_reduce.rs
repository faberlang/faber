//! Reduction-family scopes: closed reductions, scans, carried folds, and sorts.
use super::*;
use radix_hir::*;
use radix_types::TypeTable;

fn thread_directive(directive: HirFilumDirective) -> Sexp {
    Sexp::Symbol(
        match directive {
            HirFilumDirective::Lane => "lane",
            HirFilumDirective::Ordered => "ordered",
        }
        .into(),
    )
}

fn read_thread_directive(value: &Sexp) -> Result<HirFilumDirective, HirArtifactError> {
    match value {
        Sexp::Symbol(word) if word == "lane" => Ok(HirFilumDirective::Lane),
        Sexp::Symbol(word) if word == "ordered" => Ok(HirFilumDirective::Ordered),
        _ => Err(invalid("invalid collective thread directive")),
    }
}

fn binding(v: &(DefId, Symbol), i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "binding",
        [encode_def_id(v.0)?, encode_symbol(v.1, i)],
    ))
}
fn read_binding(v: &Sexp, i: &mut Interner) -> Result<(DefId, Symbol), HirArtifactError> {
    let a = children(v, "binding", 2)?;
    Ok((decode_def_id(&a[0])?, decode_symbol(&a[1], i)?))
}
fn bindings(v: &[(DefId, Symbol)], i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "bindings",
        v.iter()
            .map(|b| binding(b, i))
            .collect::<Result<Vec<_>, _>>()?,
    ))
}
fn read_bindings(v: &Sexp, i: &mut Interner) -> Result<Vec<(DefId, Symbol)>, HirArtifactError> {
    let (tag, values) = index_tag(v)?;
    if tag != "bindings" {
        return Err(invalid("expected bindings"));
    }
    values.iter().map(|v| read_binding(v, i)).collect()
}
fn block(v: &HirBlock, i: &Interner) -> Result<Sexp, HirArtifactError> {
    encode_hir_block(v, i, &|e| encode_hir_expression(e, i))
}
fn read_block(v: &Sexp, i: &mut Interner, types: &TypeTable) -> Result<HirBlock, HirArtifactError> {
    super::hir_body::decode_typed_block(v, i, &|e, i| decode_hir_expression(e, i, types), types)
}
fn statements(v: &[HirStatement], i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "prelude",
        v.iter()
            .map(|s| super::hir_body::encode_statement(s, i, &|e| encode_hir_expression(e, i)))
            .collect::<Result<Vec<_>, _>>()?,
    ))
}
fn read_statements(
    v: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<Vec<HirStatement>, HirArtifactError> {
    let (tag, values) = index_tag(v)?;
    if tag != "prelude" {
        return Err(invalid("expected prelude"));
    }
    values
        .iter()
        .map(|s| {
            super::hir_body::decode_typed_statement(
                s,
                i,
                &|e, i| decode_hir_expression(e, i, types),
                types,
            )
        })
        .collect()
}
fn optional_expr(v: &Option<Box<HirExpression>>, i: &Interner) -> Result<Sexp, HirArtifactError> {
    v.as_ref()
        .map_or(Ok(Sexp::Nil), |e| encode_hir_expression(e, i))
}
fn read_optional_expr(
    v: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<Option<Box<HirExpression>>, HirArtifactError> {
    if matches!(v, Sexp::Nil) {
        Ok(None)
    } else {
        Ok(Some(Box::new(decode_hir_expression(v, i, types)?)))
    }
}
fn op(v: HirReductionOp, i: &Interner) -> Sexp {
    match v {
        HirReductionOp::Sum => node("sum", []),
        HirReductionOp::Product => node("product", []),
        HirReductionOp::Max => node("max", []),
        HirReductionOp::Min => node("min", []),
        HirReductionOp::ArgMax => node("argmax", []),
        HirReductionOp::ArgMin => node("argmin", []),
        HirReductionOp::All => node("all", []),
        HirReductionOp::Any => node("any", []),
        HirReductionOp::Count => node("count", []),
        HirReductionOp::First => node("first", []),
        HirReductionOp::Param(s) => node("parameter", [encode_symbol(s, i)]),
    }
}
fn read_op(v: &Sexp, i: &mut Interner) -> Result<HirReductionOp, HirArtifactError> {
    match index_tag(v)? {
        ("sum", []) => Ok(HirReductionOp::Sum),
        ("product", []) => Ok(HirReductionOp::Product),
        ("max", []) => Ok(HirReductionOp::Max),
        ("min", []) => Ok(HirReductionOp::Min),
        ("argmax", []) => Ok(HirReductionOp::ArgMax),
        ("argmin", []) => Ok(HirReductionOp::ArgMin),
        ("all", []) => Ok(HirReductionOp::All),
        ("any", []) => Ok(HirReductionOp::Any),
        ("count", []) => Ok(HirReductionOp::Count),
        ("first", []) => Ok(HirReductionOp::First),
        ("parameter", [s]) => Ok(HirReductionOp::Param(decode_symbol(s, i)?)),
        _ => Err(invalid("unknown reduction op")),
    }
}
fn direction(v: &HirSortDirection, i: &Interner) -> Sexp {
    match v {
        HirSortDirection::Ascending => node("ascending", []),
        HirSortDirection::Descending => node("descending", []),
        HirSortDirection::Param(s) => node("parameter", [encode_symbol(*s, i)]),
    }
}
fn read_direction(v: &Sexp, i: &mut Interner) -> Result<HirSortDirection, HirArtifactError> {
    match index_tag(v)? {
        ("ascending", []) => Ok(HirSortDirection::Ascending),
        ("descending", []) => Ok(HirSortDirection::Descending),
        ("parameter", [s]) => Ok(HirSortDirection::Param(decode_symbol(s, i)?)),
        _ => Err(invalid("unknown sort direction")),
    }
}
fn group_domain(v: &Option<HirScanGroupDomain>) -> Sexp {
    match v {
        None => Sexp::Nil,
        Some(d) => node(
            "group-domain",
            d.key_domains.iter().map(key_domain).collect::<Vec<_>>(),
        ),
    }
}
fn key_domain(v: &HirScanKeyDomain) -> Sexp {
    match v {
        HirScanKeyDomain::IntegerRange { min, max } => {
            node("integer-range", [encode_i128(*min), encode_i128(*max)])
        }
        HirScanKeyDomain::IntegerWidth(w) => node("integer-width", [encode_numeric_width(*w)]),
    }
}
fn read_group_domain(v: &Sexp) -> Result<Option<HirScanGroupDomain>, HirArtifactError> {
    if matches!(v, Sexp::Nil) {
        return Ok(None);
    }
    let (tag, values) = index_tag(v)?;
    if tag != "group-domain" {
        return Err(invalid("expected group domain"));
    }
    let mut key_domains = Vec::with_capacity(values.len());
    for v in values {
        match index_tag(v)? {
            ("integer-range", [min, max]) => key_domains.push(HirScanKeyDomain::IntegerRange {
                min: decode_i128(min)?,
                max: decode_i128(max)?,
            }),
            ("integer-width", [w]) => {
                key_domains.push(HirScanKeyDomain::IntegerWidth(decode_numeric_width(w)?))
            }
            _ => return Err(invalid("unknown key domain")),
        }
    }
    Ok(Some(HirScanGroupDomain { key_domains }))
}
fn read_locksteps(
    v: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<Vec<HirReductionLockstep>, HirArtifactError> {
    let (tag, values) = index_tag(v)?;
    if tag != "locksteps" {
        return Err(invalid("expected locksteps"));
    }
    values
        .iter()
        .map(|v| {
            let a = children(v, "lockstep", 3)?;
            Ok(HirReductionLockstep {
                source: decode_hir_expression(&a[0], i, types)?,
                binding: read_binding(&a[1], i)?,
                raw_binding: if matches!(&a[2], Sexp::Nil) {
                    None
                } else {
                    Some(read_binding(&a[2], i)?)
                },
            })
        })
        .collect()
}
pub(super) fn encode_reduce(v: &HirExpressionKind, i: &Interner) -> Result<Sexp, HirArtifactError> {
    use HirExpressionKind as K;
    match v {
        K::Reduction {
            op: o,
            source,
            lockstep,
            coordinates,
            walk_coordinates,
            group,
            filum,
            binding: b,
            filter,
            body,
            identity,
            mutable,
            prelude,
            raw_binding,
        } => Ok(node(
            "reduction",
            [
                op(*o, i),
                encode_hir_expression(source, i)?,
                node(
                    "locksteps",
                    lockstep
                        .iter()
                        .map(|l| {
                            Ok(node(
                                "lockstep",
                                [
                                    encode_hir_expression(&l.source, i)?,
                                    binding(&l.binding, i)?,
                                    l.raw_binding
                                        .as_ref()
                                        .map_or(Ok(Sexp::Nil), |r| binding(r, i))?,
                                ],
                            ))
                        })
                        .collect::<Result<Vec<_>, HirArtifactError>>()?,
                ),
                bindings(coordinates, i)?,
                bindings(walk_coordinates, i)?,
                optional_expr(group, i)?,
                filum.map_or(Sexp::Nil, thread_directive),
                b.as_ref().map_or(Ok(Sexp::Nil), |b| binding(b, i))?,
                optional_expr(filter, i)?,
                body.as_ref().map_or(Ok(Sexp::Nil), |b| block(b, i))?,
                optional_expr(identity, i)?,
                Sexp::Bool(*mutable),
                statements(prelude, i)?,
                raw_binding
                    .as_ref()
                    .map_or(Ok(Sexp::Nil), |r| binding(r, i))?,
            ],
        )),
        K::Scan {
            op: o,
            total,
            source,
            coordinates,
            group,
            group_domain: domain,
            order,
            directive,
            binding: b,
            body,
        } => Ok(node(
            "scan",
            [
                op(*o, i),
                Sexp::Symbol(
                    match total {
                        HirScanTotal::Inclusive => "inclusive",
                        HirScanTotal::Exclusive => "exclusive",
                    }
                    .into(),
                ),
                encode_hir_expression(source, i)?,
                bindings(coordinates, i)?,
                optional_expr(group, i)?,
                group_domain(domain),
                direction(order, i),
                thread_directive(*directive),
                binding(b, i)?,
                block(body, i)?,
            ],
        )),
        K::CarriedReduction { init, carry, walk } => Ok(node(
            "carried-reduction",
            [
                encode_hir_expression(init, i)?,
                binding(carry, i)?,
                encode_hir_expression(walk, i)?,
            ],
        )),
        K::CarriedReduce {
            init,
            carry,
            state_ty,
            levels,
            nest,
        } => Ok(node(
            "carried-reduce",
            [
                encode_hir_expression(init, i)?,
                binding(carry, i)?,
                state_ty.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
                encode_u64(u64::try_from(*levels).map_err(|_| invalid("level count overflow"))?),
                encode_hir_expression(nest, i)?,
            ],
        )),
        K::Sort {
            direction: d,
            source_mode,
            source,
            binding: b,
            body,
            mutable,
        } => Ok(node(
            "sort",
            [
                direction(d, i),
                Sexp::Symbol(
                    match source_mode {
                        HirSortSource::Values => "values",
                        HirSortSource::Keys => "keys",
                    }
                    .into(),
                ),
                encode_hir_expression(source, i)?,
                b.as_ref().map_or(Ok(Sexp::Nil), |b| binding(b, i))?,
                body.as_ref().map_or(Ok(Sexp::Nil), |b| block(b, i))?,
                Sexp::Bool(*mutable),
            ],
        )),
        K::SortKeys {
            source_mode,
            source,
            keys,
            range,
        } => {
            let encoded_keys = keys
                .iter()
                .map(|key| {
                    let dir = match key.direction {
                        HirSortKeyDirection::AscNullsLast => "asc-nulls-last",
                        HirSortKeyDirection::DescNullsLast => "desc-nulls-last",
                        HirSortKeyDirection::AscNullsFirst => "asc-nulls-first",
                        HirSortKeyDirection::DescNullsFirst => "desc-nulls-first",
                    };
                    let ty = key.ty.map_or(Sexp::Nil, |ty| encode_u64(ty.0.into()));
                    node(
                        "sort-key",
                        [
                            encode_symbol(key.name, i),
                            Sexp::Symbol(dir.into()),
                            ty,
                            encode_span(key.span),
                        ],
                    )
                })
                .collect::<Vec<_>>();
            let encoded_range = match range {
                None => Sexp::Nil,
                Some(r) => {
                    let mode = match r.mode {
                        HirSortRangeMode::Range => "range",
                        HirSortRangeMode::Exclusive => "exclusive",
                        HirSortRangeMode::Inclusive => "inclusive",
                    };
                    node(
                        "sort-range",
                        [
                            Sexp::Symbol(mode.into()),
                            encode_hir_expression(&r.expr, i)?,
                            encode_span(r.span),
                        ],
                    )
                }
            };
            Ok(node(
                "sort-keys",
                [
                    Sexp::Symbol(
                        match source_mode {
                            HirSortSource::Values => "values",
                            HirSortSource::Keys => "keys",
                        }
                        .into(),
                    ),
                    encode_hir_expression(source, i)?,
                    Sexp::List(encoded_keys),
                    encoded_range,
                ],
            ))
        }
        _ => Err(invalid("expected reduction, scan or sort")),
    }
}
pub(super) fn decode_reduce(
    tag: &str,
    a: &[Sexp],
    i: &mut Interner,
    types: &TypeTable,
) -> Result<HirExpressionKind, HirArtifactError> {
    use HirExpressionKind as K;
    Ok(match (tag, a) {
        (
            "reduction",
            [
                o,
                source,
                locksteps,
                coords,
                walk,
                group,
                filum,
                b,
                filter,
                body,
                identity,
                Sexp::Bool(mutable),
                prelude,
                raw,
            ],
        ) => K::Reduction {
            op: read_op(o, i)?,
            source: Box::new(decode_hir_expression(source, i, types)?),
            lockstep: read_locksteps(locksteps, i, types)?,
            coordinates: read_bindings(coords, i)?,
            walk_coordinates: read_bindings(walk, i)?,
            group: read_optional_expr(group, i, types)?,
            filum: if matches!(filum, Sexp::Nil) {
                None
            } else {
                Some(read_thread_directive(filum)?)
            },
            binding: if matches!(b, Sexp::Nil) {
                None
            } else {
                Some(read_binding(b, i)?)
            },
            filter: read_optional_expr(filter, i, types)?,
            body: if matches!(body, Sexp::Nil) {
                None
            } else {
                Some(read_block(body, i, types)?)
            },
            identity: read_optional_expr(identity, i, types)?,
            mutable: *mutable,
            prelude: read_statements(prelude, i, types)?,
            raw_binding: if matches!(raw, Sexp::Nil) {
                None
            } else {
                Some(read_binding(raw, i)?)
            },
        },
        (
            "scan",
            [
                o,
                total,
                source,
                coords,
                group,
                domain,
                order,
                directive,
                b,
                body,
            ],
        ) => {
            let total = match total {
                Sexp::Symbol(s) if s == "inclusive" => HirScanTotal::Inclusive,
                Sexp::Symbol(s) if s == "exclusive" => HirScanTotal::Exclusive,
                _ => return Err(invalid("unknown scan total")),
            };
            K::Scan {
                op: read_op(o, i)?,
                total,
                source: Box::new(decode_hir_expression(source, i, types)?),
                coordinates: read_bindings(coords, i)?,
                group: read_optional_expr(group, i, types)?,
                group_domain: read_group_domain(domain)?,
                order: read_direction(order, i)?,
                directive: read_thread_directive(directive)?,
                binding: read_binding(b, i)?,
                body: read_block(body, i, types)?,
            }
        }
        ("carried-reduction", [init, carry, walk]) => K::CarriedReduction {
            init: Box::new(decode_hir_expression(init, i, types)?),
            carry: read_binding(carry, i)?,
            walk: Box::new(decode_hir_expression(walk, i, types)?),
        },
        ("carried-reduce", [init, carry, ty, levels, nest]) => {
            let state_ty = if matches!(ty, Sexp::Nil) {
                None
            } else {
                let ty = TypeId(index_number(ty)?);
                if ty.0 as usize >= types.type_count() {
                    return Err(invalid("state type outside table"));
                }
                Some(ty)
            };
            K::CarriedReduce {
                init: Box::new(decode_hir_expression(init, i, types)?),
                carry: read_binding(carry, i)?,
                state_ty,
                levels: usize::try_from(decode_u64(levels)?)
                    .map_err(|_| invalid("level count overflow"))?,
                nest: Box::new(decode_hir_expression(nest, i, types)?),
            }
        }
        ("sort", [d, mode, source, b, body, Sexp::Bool(mutable)]) => {
            let direction = read_direction(d, i)?;
            let source_mode = match mode {
                Sexp::Symbol(s) if s == "values" => HirSortSource::Values,
                Sexp::Symbol(s) if s == "keys" => HirSortSource::Keys,
                _ => return Err(invalid("unknown sort source")),
            };
            K::Sort {
                direction,
                source_mode,
                source: Box::new(decode_hir_expression(source, i, types)?),
                binding: if matches!(b, Sexp::Nil) {
                    None
                } else {
                    Some(read_binding(b, i)?)
                },
                body: if matches!(body, Sexp::Nil) {
                    None
                } else {
                    Some(read_block(body, i, types)?)
                },
                mutable: *mutable,
            }
        }
        ("sort-keys", [mode, source, Sexp::List(encoded_keys), encoded_range]) => {
            let source_mode = match mode {
                Sexp::Symbol(s) if s == "values" => HirSortSource::Values,
                Sexp::Symbol(s) if s == "keys" => HirSortSource::Keys,
                _ => return Err(invalid("unknown sort source")),
            };
            let mut keys = Vec::with_capacity(encoded_keys.len());
            for item in encoded_keys {
                let parts = children(item, "sort-key", 4)?;
                let name = decode_symbol(&parts[0], i)?;
                let direction = match &parts[1] {
                    Sexp::Symbol(s) if s == "asc-nulls-last" => HirSortKeyDirection::AscNullsLast,
                    Sexp::Symbol(s) if s == "desc-nulls-last" => HirSortKeyDirection::DescNullsLast,
                    Sexp::Symbol(s) if s == "asc-nulls-first" => HirSortKeyDirection::AscNullsFirst,
                    Sexp::Symbol(s) if s == "desc-nulls-first" => {
                        HirSortKeyDirection::DescNullsFirst
                    }
                    _ => return Err(invalid("unknown sort key direction")),
                };
                let ty = if matches!(parts[2], Sexp::Nil) {
                    None
                } else {
                    let id = TypeId(index_number(&parts[2])?);
                    if id.0 as usize >= types.type_count() {
                        return Err(invalid("sort key type outside table"));
                    }
                    Some(id)
                };
                let span = decode_span(&parts[3])?;
                keys.push(HirSortKey {
                    name,
                    direction,
                    ty,
                    span,
                });
            }
            let range = if matches!(encoded_range, Sexp::Nil) {
                None
            } else {
                let parts = children(encoded_range, "sort-range", 3)?;
                let mode = match &parts[0] {
                    Sexp::Symbol(s) if s == "range" => HirSortRangeMode::Range,
                    Sexp::Symbol(s) if s == "exclusive" => HirSortRangeMode::Exclusive,
                    Sexp::Symbol(s) if s == "inclusive" => HirSortRangeMode::Inclusive,
                    _ => return Err(invalid("unknown sort range mode")),
                };
                let expr = Box::new(decode_hir_expression(&parts[1], i, types)?);
                let span = decode_span(&parts[2])?;
                Some(HirSortRange { mode, expr, span })
            };
            K::SortKeys {
                source_mode,
                source: Box::new(decode_hir_expression(source, i, types)?),
                keys,
                range,
            }
        }
        _ => return Err(invalid("unknown reduction, scan or sort arity")),
    })
}
