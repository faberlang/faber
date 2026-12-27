//! Iteration scopes and their ordered bindings.
use super::*;
use radix_hir::*;
use radix_types::TypeTable;

fn bindings(v: &[(DefId, Symbol)], i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "bindings",
        v.iter()
            .map(|(d, s)| Ok(node("binding", [encode_def_id(*d)?, encode_symbol(*s, i)])))
            .collect::<Result<Vec<_>, HirArtifactError>>()?,
    ))
}
fn read_bindings(v: &Sexp, i: &mut Interner) -> Result<Vec<(DefId, Symbol)>, HirArtifactError> {
    let (tag, values) = index_tag(v)?;
    if tag != "bindings" {
        return Err(invalid("expected bindings"));
    }
    values
        .iter()
        .map(|v| {
            let a = children(v, "binding", 2)?;
            Ok((decode_def_id(&a[0])?, decode_symbol(&a[1], i)?))
        })
        .collect()
}
fn expressions(v: &[HirExpression], i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "expressions",
        v.iter()
            .map(|e| encode_hir_expression(e, i))
            .collect::<Result<Vec<_>, _>>()?,
    ))
}
fn read_expressions(
    v: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<Vec<HirExpression>, HirArtifactError> {
    let (tag, values) = index_tag(v)?;
    if tag != "expressions" {
        return Err(invalid("expected expressions"));
    }
    values
        .iter()
        .map(|e| decode_hir_expression(e, i, types))
        .collect()
}
fn block(v: &HirBlock, i: &Interner) -> Result<Sexp, HirArtifactError> {
    encode_hir_block(v, i, &|e| encode_hir_expression(e, i))
}
fn read_block(v: &Sexp, i: &mut Interner, types: &TypeTable) -> Result<HirBlock, HirArtifactError> {
    super::hir_body::decode_typed_block(v, i, &|e, i| decode_hir_expression(e, i, types), types)
}
fn field_steps(steps: &[HirFieldStep], i: &Interner) -> Result<Sexp, HirArtifactError> {
    Ok(node(
        "field-steps",
        steps
            .iter()
            .map(|step| {
                Ok(node(
                    "field-step",
                    [encode_symbol(step.name, i), block(&step.body, i)?],
                ))
            })
            .collect::<Result<Vec<_>, HirArtifactError>>()?,
    ))
}

fn read_field_steps(
    v: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<Vec<HirFieldStep>, HirArtifactError> {
    let (tag, steps) = index_tag(v)?;
    if tag != "field-steps" {
        return Err(invalid("expected field steps"));
    }
    steps
        .iter()
        .map(|step| {
            let a = children(step, "field-step", 2)?;
            Ok(HirFieldStep {
                name: decode_symbol(&a[0], i)?,
                body: Box::new(read_block(&a[1], i, types)?),
            })
        })
        .collect()
}

fn guard(v: &Option<HirLoopGuard>, i: &Interner) -> Result<Sexp, HirArtifactError> {
    match v {
        None => Ok(Sexp::Nil),
        Some(g) => Ok(node(
            "guard",
            [
                Sexp::Symbol(
                    match g.polarity {
                        HirLoopGuardPolarity::While => "while",
                        HirLoopGuardPolarity::Until => "until",
                    }
                    .into(),
                ),
                encode_hir_expression(&g.cond, i)?,
            ],
        )),
    }
}
fn read_guard(
    v: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<Option<HirLoopGuard>, HirArtifactError> {
    if matches!(v, Sexp::Nil) {
        return Ok(None);
    }
    let a = children(v, "guard", 2)?;
    let polarity = match &a[0] {
        Sexp::Symbol(s) if s == "while" => HirLoopGuardPolarity::While,
        Sexp::Symbol(s) if s == "until" => HirLoopGuardPolarity::Until,
        _ => return Err(invalid("unknown guard polarity")),
    };
    Ok(Some(HirLoopGuard {
        polarity,
        cond: Box::new(decode_hir_expression(&a[1], i, types)?),
    }))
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
fn boolean(v: &Sexp) -> Result<bool, HirArtifactError> {
    if let Sexp::Bool(b) = v {
        Ok(*b)
    } else {
        Err(invalid("expected boolean"))
    }
}

/// One authored thread directive: `(thread <mode> <domain>)`, or nil when absent.
fn encode_thread(filum: &Option<HirFilum>) -> Result<Sexp, HirArtifactError> {
    Ok(match filum {
        None => Sexp::Nil,
        Some(f) => node(
            "thread",
            [
                Sexp::Symbol(
                    match f.mode {
                        HirFilumMode::Lane => "lane",
                        HirFilumMode::Group => "group",
                    }
                    .into(),
                ),
                encode_u64(f.domain.into()),
            ],
        ),
    })
}

fn read_thread(filum: &Sexp) -> Result<Option<HirFilum>, HirArtifactError> {
    if matches!(filum, Sexp::Nil) {
        return Ok(None);
    }
    let f = children(filum, "thread", 2)?;
    let mode = match &f[0] {
        Sexp::Symbol(s) if s == "lane" => HirFilumMode::Lane,
        Sexp::Symbol(s) if s == "group" => HirFilumMode::Group,
        _ => return Err(invalid("unknown thread mode")),
    };
    Ok(Some(HirFilum {
        mode,
        domain: index_number(&f[1])?,
    }))
}

pub(super) fn encode_loop(v: &HirExpressionKind, i: &Interner) -> Result<Sexp, HirArtifactError> {
    use HirExpressionKind as K;
    match v {
        K::For {
            mode,
            coordinates,
            filum,
            binding,
            binding_name,
            binding_ty,
            iter,
            guard_prelude_len,
            guard: g,
            filter,
            body,
            mutable,
        } => {
            let filum = encode_thread(filum)?;
            Ok(node(
                "for",
                [
                    Sexp::Symbol(
                        match mode {
                            HirForMode::From => "from",
                            HirForMode::Ref => "ref",
                            HirForMode::Range => "range",
                        }
                        .into(),
                    ),
                    bindings(coordinates, i)?,
                    filum,
                    encode_def_id(*binding)?,
                    encode_symbol(*binding_name, i),
                    binding_ty.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
                    encode_hir_expression(iter, i)?,
                    encode_u64(
                        u64::try_from(*guard_prelude_len)
                            .map_err(|_| invalid("prelude length overflow"))?,
                    ),
                    guard(g, i)?,
                    optional_expr(filter, i)?,
                    block(body, i)?,
                    Sexp::Bool(*mutable),
                ],
            ))
        }
        K::ForLockstep {
            sources,
            coordinates,
            bindings: b,
            guard_prelude_len,
            guard: g,
            filter,
            body,
            mutable,
            thread,
        } => Ok(node(
            "for-lockstep",
            [
                expressions(sources, i)?,
                bindings(coordinates, i)?,
                bindings(b, i)?,
                encode_u64(
                    u64::try_from(*guard_prelude_len)
                        .map_err(|_| invalid("prelude length overflow"))?,
                ),
                guard(g, i)?,
                optional_expr(filter, i)?,
                block(body, i)?,
                Sexp::Bool(*mutable),
                encode_thread(thread)?,
            ],
        )),
        K::ForRange {
            ranges,
            bindings: b,
            body,
            mutable,
        } => Ok(node(
            "for-range",
            [
                expressions(ranges, i)?,
                bindings(b, i)?,
                block(body, i)?,
                Sexp::Bool(*mutable),
            ],
        )),
        K::ForFields {
            source,
            name_binding,
            name_binding_name,
            value_binding,
            value_binding_name,
            guard: g,
            filter,
            authored_body,
            steps,
        } => Ok(node(
            "for-fields",
            [
                encode_hir_expression(source, i)?,
                encode_def_id(*name_binding)?,
                encode_symbol(*name_binding_name, i),
                encode_def_id(*value_binding)?,
                encode_symbol(*value_binding_name, i),
                guard(g, i)?,
                optional_expr(filter, i)?,
                block(authored_body, i)?,
                field_steps(steps, i)?,
            ],
        )),
        K::MapFields {
            source,
            binder,
            binder_name,
            additional,
            name_binding,
            coordinates,
            space_map,
            conversion,
            authored_body,
            steps,
        } => {
            let mut encoded = vec![
                encode_hir_expression(source, i)?,
                encode_def_id(*binder)?,
                encode_symbol(*binder_name, i),
                conversion.map_or(Sexp::Nil, |ty| encode_u64(ty.0.into())),
                block(authored_body, i)?,
                field_steps(steps, i)?,
                node(
                    "map-sources",
                    additional
                        .iter()
                        .map(|(source, def, name)| {
                            Ok(node(
                                "map-source",
                                [
                                    encode_hir_expression(source, i)?,
                                    encode_def_id(*def)?,
                                    encode_symbol(*name, i),
                                ],
                            ))
                        })
                        .collect::<Result<Vec<_>, HirArtifactError>>()?,
                ),
                match name_binding {
                    Some((def, name)) => {
                        node("binding", [encode_def_id(*def)?, encode_symbol(*name, i)])
                    }
                    None => Sexp::Nil,
                },
            ];
            if !coordinates.is_empty() || *space_map {
                encoded.push(node(
                    "map-coordinates",
                    coordinates
                        .iter()
                        .map(|(def, name)| {
                            Ok(node(
                                "binding",
                                [encode_def_id(*def)?, encode_symbol(*name, i)],
                            ))
                        })
                        .collect::<Result<Vec<_>, HirArtifactError>>()?,
                ));
            }
            if *space_map {
                encoded.push(node("space-map", []));
            }
            Ok(node("map-fields", encoded))
        }
        _ => Err(invalid("expected iteration expression")),
    }
}
pub(super) fn decode_loop(
    tag: &str,
    a: &[Sexp],
    i: &mut Interner,
    types: &TypeTable,
) -> Result<HirExpressionKind, HirArtifactError> {
    use HirExpressionKind as K;
    let len =
        |v: &Sexp| usize::try_from(decode_u64(v)?).map_err(|_| invalid("prelude length overflow"));
    Ok(match (tag, a) {
        (
            "for",
            [
                mode,
                coords,
                filum,
                binding,
                name,
                ty,
                iter,
                prelude,
                g,
                filter,
                body,
                mutable,
            ],
        ) => {
            let mode = match mode {
                Sexp::Symbol(s) if s == "from" => HirForMode::From,
                Sexp::Symbol(s) if s == "ref" => HirForMode::Ref,
                Sexp::Symbol(s) if s == "range" => HirForMode::Range,
                _ => return Err(invalid("unknown iteration mode")),
            };
            let filum = read_thread(filum)?;
            let binding_ty = if matches!(ty, Sexp::Nil) {
                None
            } else {
                let ty = TypeId(index_number(ty)?);
                if ty.0 as usize >= types.type_count() {
                    return Err(invalid("binding type outside table"));
                }
                Some(ty)
            };
            K::For {
                mode,
                coordinates: read_bindings(coords, i)?,
                filum,
                binding: decode_def_id(binding)?,
                binding_name: decode_symbol(name, i)?,
                binding_ty,
                iter: Box::new(decode_hir_expression(iter, i, types)?),
                guard_prelude_len: len(prelude)?,
                guard: read_guard(g, i, types)?,
                filter: read_optional_expr(filter, i, types)?,
                body: read_block(body, i, types)?,
                mutable: boolean(mutable)?,
            }
        }
        (
            "for-lockstep",
            [
                sources,
                coords,
                bindings,
                prelude,
                g,
                filter,
                body,
                mutable,
                thread,
            ],
        ) => K::ForLockstep {
            sources: read_expressions(sources, i, types)?,
            coordinates: read_bindings(coords, i)?,
            bindings: read_bindings(bindings, i)?,
            guard_prelude_len: len(prelude)?,
            guard: read_guard(g, i, types)?,
            filter: read_optional_expr(filter, i, types)?,
            body: read_block(body, i, types)?,
            mutable: boolean(mutable)?,
            thread: read_thread(thread)?,
        },
        ("for-range", [ranges, bindings, body, mutable]) => K::ForRange {
            ranges: read_expressions(ranges, i, types)?,
            bindings: read_bindings(bindings, i)?,
            body: read_block(body, i, types)?,
            mutable: boolean(mutable)?,
        },
        (
            "for-fields",
            [
                source,
                name,
                name_spelling,
                value,
                value_spelling,
                g,
                filter,
                authored,
                steps,
            ],
        ) => K::ForFields {
            source: Box::new(decode_hir_expression(source, i, types)?),
            name_binding: decode_def_id(name)?,
            name_binding_name: decode_symbol(name_spelling, i)?,
            value_binding: decode_def_id(value)?,
            value_binding_name: decode_symbol(value_spelling, i)?,
            guard: read_guard(g, i, types)?,
            filter: read_optional_expr(filter, i, types)?,
            authored_body: Box::new(read_block(authored, i, types)?),
            steps: read_field_steps(steps, i, types)?,
        },
        ("map-fields", [source, binder, spelling, conversion, authored, steps]) => {
            return decode_loop(
                tag,
                &[
                    source.clone(),
                    binder.clone(),
                    spelling.clone(),
                    conversion.clone(),
                    authored.clone(),
                    steps.clone(),
                    node("map-sources", []),
                    Sexp::Nil,
                ],
                i,
                types,
            );
        }
        (
            "map-fields",
            [
                source,
                binder,
                spelling,
                conversion,
                authored,
                steps,
                additional,
                name_binding,
            ],
        ) => {
            return decode_loop(
                tag,
                &[
                    source.clone(),
                    binder.clone(),
                    spelling.clone(),
                    conversion.clone(),
                    authored.clone(),
                    steps.clone(),
                    additional.clone(),
                    name_binding.clone(),
                    node("map-coordinates", []),
                ],
                i,
                types,
            );
        }
        (
            "map-fields",
            [
                source,
                binder,
                spelling,
                conversion,
                authored,
                steps,
                additional,
                name_binding,
                coordinates,
            ],
        ) => {
            return decode_loop(
                tag,
                &[
                    source.clone(),
                    binder.clone(),
                    spelling.clone(),
                    conversion.clone(),
                    authored.clone(),
                    steps.clone(),
                    additional.clone(),
                    name_binding.clone(),
                    coordinates.clone(),
                    Sexp::Nil,
                ],
                i,
                types,
            );
        }
        (
            "map-fields",
            [
                source,
                binder,
                spelling,
                conversion,
                authored,
                steps,
                additional,
                name_binding,
                coordinates,
                space_map,
            ],
        ) => K::MapFields {
            source: Box::new(decode_hir_expression(source, i, types)?),
            binder: decode_def_id(binder)?,
            binder_name: decode_symbol(spelling, i)?,
            additional: {
                let (tag, values) = index_tag(additional)?;
                if tag != "map-sources" {
                    return Err(invalid("expected map sources"));
                }
                values
                    .iter()
                    .map(|v| {
                        let a = children(v, "map-source", 3)?;
                        Ok((
                            decode_hir_expression(&a[0], i, types)?,
                            decode_def_id(&a[1])?,
                            decode_symbol(&a[2], i)?,
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?
            },
            name_binding: if matches!(name_binding, Sexp::Nil) {
                None
            } else {
                let a = children(name_binding, "binding", 2)?;
                Some((decode_def_id(&a[0])?, decode_symbol(&a[1], i)?))
            },
            coordinates: {
                let (tag, values) = index_tag(coordinates)?;
                if tag != "map-coordinates" {
                    return Err(invalid("expected map coordinates"));
                }
                values
                    .iter()
                    .map(|v| {
                        let a = children(v, "binding", 2)?;
                        Ok((decode_def_id(&a[0])?, decode_symbol(&a[1], i)?))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?
            },
            space_map: if matches!(space_map, Sexp::Nil) {
                false
            } else {
                children(space_map, "space-map", 0)?;
                true
            },
            conversion: if matches!(conversion, Sexp::Nil) {
                None
            } else {
                let ty = TypeId(index_number(conversion)?);
                if ty.0 as usize >= types.type_count() {
                    return Err(invalid("field map conversion type outside table"));
                }
                Some(ty)
            },
            authored_body: Box::new(read_block(authored, i, types)?),
            steps: read_field_steps(steps, i, types)?,
        },
        _ => return Err(invalid("unknown iteration or arity")),
    })
}
