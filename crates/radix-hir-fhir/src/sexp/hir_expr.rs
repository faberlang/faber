//! Recursive expression envelopes and executable block integration.
use super::hir_expr_ops::*;
use super::*;
use radix_hir::{HirExpression, HirExpressionKind as K, HirId};
use radix_types::TypeTable;

/// Encode the supported executable expression forms.
///
/// # Errors
/// Rejects unsupported expressions and invalid nested identities.
pub fn encode_hir_expression(v: &HirExpression, i: &Interner) -> Result<Sexp, HirArtifactError> {
    let block = |b: &_| encode_hir_block(b, i, &|x| encode_hir_expression(x, i));
    let kind = match &v.kind {
        K::Literal(l) => node("literal", [encode_hir_literal(l, i)]),
        K::Path(d) => node("path", [encode_def_id(*d)?]),
        K::Empty => node("empty", []),
        K::Binary(op, l, r) => node(
            "binary",
            [
                encode_binary(*op),
                encode_hir_expression(l, i)?,
                encode_hir_expression(r, i)?,
            ],
        ),
        K::Unary(op, x) => node("unary", [encode_unary(*op), encode_hir_expression(x, i)?]),
        K::Block(b) => node("block-expr", [block(b)?]),
        K::If {
            cond,
            then_block,
            then_catch,
            else_block,
        } => node(
            "if",
            [
                encode_hir_expression(cond, i)?,
                block(then_block)?,
                then_catch
                    .as_ref()
                    .map_or(Ok(Sexp::Nil), |c| super::hir_expr_scope::encode_catch(c, i))?,
                else_block.as_ref().map_or(Ok(Sexp::Nil), block)?,
            ],
        ),
        K::Call(callee, types, args, err) => {
            let [types, args, err] = super::hir_expr_call::encode_call_args(types, args, *err, i)?;
            node(
                "call",
                [encode_hir_expression(callee, i)?, types, args, err],
            )
        }
        K::MethodCall(receiver, name, types, args, err) => {
            let [types, args, err] = super::hir_expr_call::encode_call_args(types, args, *err, i)?;
            node(
                "method-call",
                [
                    encode_hir_expression(receiver, i)?,
                    encode_symbol(*name, i),
                    types,
                    args,
                    err,
                ],
            )
        }
        K::Comptime(x) => node("compile-time", [encode_hir_expression(x, i)?]),
        K::Panic(x) => node("panic", [encode_hir_expression(x, i)?]),
        K::Throw(x) => node("throw", [encode_hir_expression(x, i)?]),
        K::LegacySuspend(x) => node("legacy-suspend", [encode_hir_expression(x, i)?]),
        K::ReturnAwait(x) => node("return-await", [encode_hir_expression(x, i)?]),
        K::Await(x) => node("await", [encode_hir_expression(x, i)?]),
        K::Yield(x) => node("yield", [encode_hir_expression(x, i)?]),
        K::Deref(x) => node("deref", [encode_hir_expression(x, i)?]),
        K::ReadLine => node("read-all", []),
        K::Embed(path) => node("embed", [encode_symbol(*path, i)]),
        K::Range {
            start,
            end,
            step,
            step_fact,
            implied_start,
            descending,
            kind,
        } => node(
            "range",
            [
                encode_hir_expression(start, i)?,
                encode_hir_expression(end, i)?,
                step.as_ref()
                    .map_or(Ok(Sexp::Nil), |e| encode_hir_expression(e, i))?,
                Sexp::Bool(*implied_start),
                Sexp::Bool(*descending),
                Sexp::Symbol(
                    match kind {
                        radix_hir::HirRangeKind::Inclusive => "inclusive",
                        radix_hir::HirRangeKind::Exclusive => "exclusive",
                    }
                    .into(),
                ),
                Sexp::Symbol(
                    match step_fact {
                        radix_hir::HirRangeStepFact::Absent => "absent",
                        radix_hir::HirRangeStepFact::KnownPositive => "known-positive",
                        radix_hir::HirRangeStepFact::KnownNonpositive => "known-nonpositive",
                        radix_hir::HirRangeStepFact::Unknown => "unknown",
                    }
                    .into(),
                ),
            ],
        ),
        K::Assign(a, b) => node(
            "assign",
            [encode_hir_expression(a, i)?, encode_hir_expression(b, i)?],
        ),
        K::Index(a, b) => node(
            "index",
            [encode_hir_expression(a, i)?, encode_hir_expression(b, i)?],
        ),
        K::Field(a, field) => node(
            "field",
            [encode_hir_expression(a, i)?, encode_symbol(*field, i)],
        ),
        K::PolicyDispatch {
            param,
            param_span,
            arms,
            exhaustive,
        } => super::hir_expr_match::encode_policy(*param, *param_span, arms, *exhaustive, i)?,
        K::PolicyTest {
            param,
            member,
            negated,
            member_span,
        } => node(
            "policy-test",
            [
                encode_symbol(*param, i),
                encode_symbol(*member, i),
                Sexp::Bool(*negated),
                encode_span(*member_span),
            ],
        ),
        K::Reduction { .. }
        | K::Scan { .. }
        | K::CarriedReduction { .. }
        | K::CarriedReduce { .. }
        | K::Sort { .. }
        | K::SortKeys { .. } => super::hir_expr_reduce::encode_reduce(&v.kind, i)?,
        K::For { .. }
        | K::ForLockstep { .. }
        | K::ForRange { .. }
        | K::ForFields { .. }
        | K::MapFields { .. } => super::hir_expr_loop::encode_loop(&v.kind, i)?,
        K::Closure(params, ret, err, body) => {
            super::hir_expr_scope::encode_closure(params, *ret, *err, body, i)?
        }
        K::Handled { body, catch } => node(
            "handled",
            [block(body)?, super::hir_expr_scope::encode_catch(catch, i)?],
        ),
        K::Trap(body) => node("trap", [block(body)?]),
        K::CallDefault {
            body,
            default,
            err_ty,
        } => node(
            "call-default",
            [
                block(body)?,
                encode_hir_expression(default, i)?,
                err_ty.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
            ],
        ),
        K::Match {
            scrutinees,
            arms,
            exhaustive,
        } => super::hir_expr_match::encode_match(scrutinees, arms, *exhaustive, i)?,
        K::Array(elements) => node(
            "array",
            elements
                .iter()
                .map(|element| match element {
                    radix_hir::HirArrayElement::Expr(e) => {
                        Ok(node("element", [encode_hir_expression(e, i)?]))
                    }
                    radix_hir::HirArrayElement::Spread(e) => {
                        Ok(node("spread", [encode_hir_expression(e, i)?]))
                    }
                    radix_hir::HirArrayElement::Infer(span) => {
                        Ok(node("infer", [encode_span(*span)]))
                    }
                })
                .collect::<Result<Vec<_>, HirArtifactError>>()?,
        ),
        K::Struct(def, fields) => node(
            "struct-literal",
            [
                encode_def_id(*def)?,
                node(
                    "fields",
                    fields
                        .iter()
                        .map(|(name, value)| {
                            Ok(node(
                                "field-value",
                                [encode_symbol(*name, i), encode_hir_expression(value, i)?],
                            ))
                        })
                        .collect::<Result<Vec<_>, HirArtifactError>>()?,
                ),
            ],
        ),
        K::Tuple(elements, explicit_types) => node(
            "tuple",
            [
                node(
                    "elements",
                    elements
                        .iter()
                        .map(|e| encode_hir_expression(e, i))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                explicit_types.as_ref().map_or(Sexp::Nil, |ts| {
                    node("types", ts.iter().map(|t| encode_u64(t.0.into())))
                }),
            ],
        ),
        K::Widen { operand, from, to } => node(
            "widen",
            [
                encode_hir_expression(operand, i)?,
                encode_u64(from.0.into()),
                encode_u64(to.0.into()),
            ],
        ),
        K::TypeCheck { positive, expr, ty } => node(
            "type-check",
            [
                Sexp::Bool(*positive),
                encode_hir_expression(expr, i)?,
                encode_u64(ty.0.into()),
            ],
        ),
        K::Conversion {
            source,
            target,
            params,
            recovery,
            route,
            implicit,
        } => node(
            "conversion",
            [
                encode_hir_expression(source, i)?,
                match target {
                    radix_hir::HirConversionTarget::Type(t) => encode_u64(t.0.into()),
                },
                node("parameters", params.iter().map(|s| encode_symbol(*s, i))),
                recovery
                    .as_ref()
                    .map_or(Ok(Sexp::Nil), |e| encode_hir_expression(e, i))?,
                route
                    .as_ref()
                    .map_or(Ok(Sexp::Nil), |r| encode_hir_conversion_route(r, i))?,
                implicit
                    .as_ref()
                    .map_or(Ok(Sexp::Nil), |s| super::hir_body::encode_store(s, i))?,
            ],
        ),
        K::FormatCall(template, args) => node(
            "format-call",
            [
                encode_symbol(*template, i),
                node(
                    "arguments",
                    args.iter()
                        .map(|arg| encode_hir_expression(arg, i))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            ],
        ),
        K::Assert(condition, message) => node(
            "assert",
            [
                encode_hir_expression(condition, i)?,
                message
                    .as_ref()
                    .map_or(Ok(Sexp::Nil), |m| encode_hir_expression(m, i))?,
            ],
        ),
        K::Ascribe {
            source,
            target,
            entries,
        } => node(
            "ascribe",
            [
                encode_hir_expression(source, i)?,
                encode_u64(target.0.into()),
                entries.as_ref().map_or(Ok(Sexp::Nil), |entries| {
                    Ok(node(
                        "entries",
                        entries
                            .iter()
                            .map(|field| encode_object_field(field, i))
                            .collect::<Result<Vec<_>, HirArtifactError>>()?,
                    ))
                })?,
            ],
        ),
        K::Gradient { .. }
        | K::OptionalChain(..)
        | K::NonNull(..)
        | K::Marked { .. }
        | K::ConversionAssign { .. }
        | K::Route { .. }
        | K::Ref(..)
        | K::CopyInto { .. }
        | K::SinkInto { .. }
        | K::Format { .. }
        | K::ShapedConversion(_)
        | K::ShapedConversionAssign(_)
        | K::ShapedCompare(..) => super::hir_expr_places::encode(&v.kind, i)?,
        K::PointConstruct {
            space,
            target,
            fields,
        } => node(
            "point-construct",
            [
                super::hir_decl::encode_space_expr(space, i)?,
                encode_u64(target.0.into()),
                node(
                    "fields",
                    fields
                        .iter()
                        .map(|field| encode_object_field(field, i))
                        .collect::<Result<Vec<_>, HirArtifactError>>()?,
                ),
            ],
        ),
        K::SpaceSpecialize { space } => node(
            "space-specialize",
            [super::hir_decl::encode_space_expr(space, i)?],
        ),
        K::Error => {
            return Err(invalid("unsupported expression kind"));
        }
    };
    Ok(node(
        "expression",
        [
            encode_u64(v.id.0.into()),
            encode_span(v.span),
            v.ty.map_or(Sexp::Nil, |t| encode_u64(t.0.into())),
            kind,
        ],
    ))
}

/// Decode supported expressions against the destination type and symbol tables.
///
/// # Errors
/// Rejects malformed nested forms and out-of-table types.
pub fn decode_hir_expression(
    v: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<HirExpression, HirArtifactError> {
    let a = children(v, "expression", 4)?;
    let ty = if matches!(a[2], Sexp::Nil) {
        None
    } else {
        let ty = TypeId(index_number(&a[2])?);
        if ty.0 as usize >= types.type_count() {
            return Err(invalid("expression type outside table"));
        }
        Some(ty)
    };
    let decode_block = |v: &Sexp, i: &mut Interner| {
        super::hir_body::decode_typed_block(v, i, &|v, i| decode_hir_expression(v, i, types), types)
    };
    let kind = match index_tag(&a[3])? {
        ("array", elements) => K::Array(
            elements
                .iter()
                .map(|element| match index_tag(element)? {
                    ("element", [e]) => Ok(radix_hir::HirArrayElement::Expr(
                        decode_hir_expression(e, i, types)?,
                    )),
                    ("spread", [e]) => Ok(radix_hir::HirArrayElement::Spread(
                        decode_hir_expression(e, i, types)?,
                    )),
                    ("infer", [span]) => Ok(radix_hir::HirArrayElement::Infer(decode_span(span)?)),
                    _ => Err(invalid("unknown array element or arity")),
                })
                .collect::<Result<Vec<_>, HirArtifactError>>()?,
        ),
        ("struct-literal", [def, fields]) => {
            let (tag, fields) = index_tag(fields)?;
            if tag != "fields" {
                return Err(invalid("expected struct fields"));
            }
            K::Struct(
                decode_def_id(def)?,
                fields
                    .iter()
                    .map(|field| {
                        let a = children(field, "field-value", 2)?;
                        Ok((
                            decode_symbol(&a[0], i)?,
                            decode_hir_expression(&a[1], i, types)?,
                        ))
                    })
                    .collect::<Result<Vec<_>, HirArtifactError>>()?,
            )
        }
        ("tuple", [elements, explicit_types]) => {
            let (tag, elements) = index_tag(elements)?;
            if tag != "elements" {
                return Err(invalid("expected tuple elements"));
            }
            let elements = elements
                .iter()
                .map(|e| decode_hir_expression(e, i, types))
                .collect::<Result<Vec<_>, _>>()?;
            let explicit_types = if matches!(explicit_types, Sexp::Nil) {
                None
            } else {
                let (tag, entries) = index_tag(explicit_types)?;
                if tag != "types" {
                    return Err(invalid("expected tuple types"));
                }
                Some(
                    entries
                        .iter()
                        .map(|entry| {
                            let ty = TypeId(index_number(entry)?);
                            if ty.0 as usize >= types.type_count() {
                                return Err(invalid("tuple type outside table"));
                            }
                            Ok(ty)
                        })
                        .collect::<Result<Vec<_>, HirArtifactError>>()?,
                )
            };
            K::Tuple(elements, explicit_types)
        }
        ("widen", [operand, from, to]) => {
            let from = TypeId(index_number(from)?);
            let to = TypeId(index_number(to)?);
            if from.0 as usize >= types.type_count() || to.0 as usize >= types.type_count() {
                return Err(invalid("widen type outside table"));
            }
            K::Widen {
                operand: Box::new(decode_hir_expression(operand, i, types)?),
                from,
                to,
            }
        }
        ("type-check", [Sexp::Bool(positive), expr, ty]) => {
            let ty = TypeId(index_number(ty)?);
            if ty.0 as usize >= types.type_count() {
                return Err(invalid("type-check type outside table"));
            }
            K::TypeCheck {
                positive: *positive,
                expr: Box::new(decode_hir_expression(expr, i, types)?),
                ty,
            }
        }
        ("conversion", [source, target, params, recovery, route, implicit]) => {
            let target = TypeId(index_number(target)?);
            if target.0 as usize >= types.type_count() {
                return Err(invalid("conversion type outside table"));
            }
            let (tag, params) = index_tag(params)?;
            if tag != "parameters" {
                return Err(invalid("expected conversion parameters"));
            }
            K::Conversion {
                source: Box::new(decode_hir_expression(source, i, types)?),
                target: radix_hir::HirConversionTarget::Type(target),
                params: params
                    .iter()
                    .map(|p| decode_symbol(p, i))
                    .collect::<Result<Vec<_>, _>>()?,
                recovery: if matches!(recovery, Sexp::Nil) {
                    None
                } else {
                    Some(Box::new(decode_hir_expression(recovery, i, types)?))
                },
                route: if matches!(route, Sexp::Nil) {
                    None
                } else {
                    Some(decode_hir_conversion_route(route, i)?)
                },
                implicit: if matches!(implicit, Sexp::Nil) {
                    None
                } else {
                    Some(super::hir_body::decode_store(implicit, i)?)
                },
            }
        }
        ("format-call", [template, args]) => {
            let template = decode_symbol(template, i)?;
            let (tag, args) = index_tag(args)?;
            if tag != "arguments" {
                return Err(invalid("expected format arguments"));
            }
            K::FormatCall(
                template,
                args.iter()
                    .map(|arg| decode_hir_expression(arg, i, types))
                    .collect::<Result<Vec<_>, _>>()?,
            )
        }
        ("assert", [condition, message]) => K::Assert(
            Box::new(decode_hir_expression(condition, i, types)?),
            if matches!(message, Sexp::Nil) {
                None
            } else {
                Some(Box::new(decode_hir_expression(message, i, types)?))
            },
        ),
        ("literal", [v]) => K::Literal(decode_hir_literal(v, i)?),
        ("path", [v]) => K::Path(decode_def_id(v)?),
        ("empty", []) => K::Empty,
        ("binary", [op, l, r]) => K::Binary(
            decode_binary(op)?,
            Box::new(decode_hir_expression(l, i, types)?),
            Box::new(decode_hir_expression(r, i, types)?),
        ),
        ("unary", [op, x]) => K::Unary(
            decode_unary(op)?,
            Box::new(decode_hir_expression(x, i, types)?),
        ),
        ("block-expr", [v]) => K::Block(decode_block(v, i)?),
        ("if", [c, t, catch, e]) => K::If {
            cond: Box::new(decode_hir_expression(c, i, types)?),
            then_block: decode_block(t, i)?,
            then_catch: if matches!(catch, Sexp::Nil) {
                None
            } else {
                Some(Box::new(super::hir_expr_scope::decode_catch(
                    catch, i, types,
                )?))
            },
            else_block: if matches!(e, Sexp::Nil) {
                None
            } else {
                Some(decode_block(e, i)?)
            },
        },
        ("call", [callee, ts, args, err]) => {
            let callee = Box::new(decode_hir_expression(callee, i, types)?);
            let (ts, args, err) = super::hir_expr_call::decode_call_args(ts, args, err, i, types)?;
            K::Call(callee, ts, args, err)
        }
        ("method-call", [receiver, name, ts, args, err]) => {
            let receiver = Box::new(decode_hir_expression(receiver, i, types)?);
            let name = decode_symbol(name, i)?;
            let (ts, args, err) = super::hir_expr_call::decode_call_args(ts, args, err, i, types)?;
            K::MethodCall(receiver, name, ts, args, err)
        }
        ("compile-time", [x]) => K::Comptime(Box::new(decode_hir_expression(x, i, types)?)),
        ("panic", [x]) => K::Panic(Box::new(decode_hir_expression(x, i, types)?)),
        ("throw", [x]) => K::Throw(Box::new(decode_hir_expression(x, i, types)?)),
        ("legacy-suspend", [x]) => K::LegacySuspend(Box::new(decode_hir_expression(x, i, types)?)),
        ("return-await", [x]) => K::ReturnAwait(Box::new(decode_hir_expression(x, i, types)?)),
        ("await", [x]) => K::Await(Box::new(decode_hir_expression(x, i, types)?)),
        ("yield", [x]) => K::Yield(Box::new(decode_hir_expression(x, i, types)?)),
        ("deref", [x]) => K::Deref(Box::new(decode_hir_expression(x, i, types)?)),
        ("read-all", []) => K::ReadLine,
        ("embed", [path]) => K::Embed(decode_symbol(path, i)?),
        (
            "range",
            [
                start,
                end,
                step,
                Sexp::Bool(implied_start),
                Sexp::Bool(descending),
                kind,
                fact,
            ],
        ) => decode_range(
            start,
            end,
            step,
            *implied_start,
            *descending,
            Some(fact),
            kind,
            i,
            types,
        )?,
        ("range", [start, end, step, Sexp::Bool(implied_start), kind]) => decode_range(
            start,
            end,
            step,
            *implied_start,
            false,
            None,
            kind,
            i,
            types,
        )?,
        ("range", [start, end, step, Sexp::Bool(implied_start), kind, fact]) => decode_range(
            start,
            end,
            step,
            *implied_start,
            false,
            Some(fact),
            kind,
            i,
            types,
        )?,
        ("assign", [a, b]) => K::Assign(
            Box::new(decode_hir_expression(a, i, types)?),
            Box::new(decode_hir_expression(b, i, types)?),
        ),
        ("index", [a, b]) => K::Index(
            Box::new(decode_hir_expression(a, i, types)?),
            Box::new(decode_hir_expression(b, i, types)?),
        ),
        ("field", [a, field]) => K::Field(
            Box::new(decode_hir_expression(a, i, types)?),
            decode_symbol(field, i)?,
        ),
        ("policy-dispatch", args) => super::hir_expr_match::decode_policy(args, i, types)?,
        ("policy-test", [param, member, Sexp::Bool(negated), span]) => K::PolicyTest {
            param: decode_symbol(param, i)?,
            member: decode_symbol(member, i)?,
            negated: *negated,
            member_span: decode_span(span)?,
        },
        (
            tag @ ("reduction" | "scan" | "carried-reduction" | "carried-reduce" | "sort"
            | "sort-keys"),
            args,
        ) => super::hir_expr_reduce::decode_reduce(tag, args, i, types)?,
        (tag @ ("for" | "for-lockstep" | "for-range" | "for-fields" | "map-fields"), args) => {
            super::hir_expr_loop::decode_loop(tag, args, i, types)?
        }
        ("closure", args) => super::hir_expr_scope::decode_closure(args, i, types)?,
        ("handled", [body, catch]) => K::Handled {
            body: decode_block(body, i)?,
            catch: Box::new(super::hir_expr_scope::decode_catch(catch, i, types)?),
        },
        ("trap", [body]) => K::Trap(Box::new(decode_block(body, i)?)),
        ("call-default", [body, default, err]) => {
            let err_ty = if matches!(err, Sexp::Nil) {
                None
            } else {
                let ty = TypeId(index_number(err)?);
                if ty.0 as usize >= types.type_count() {
                    return Err(invalid("error type outside table"));
                }
                Some(ty)
            };
            K::CallDefault {
                body: Box::new(decode_block(body, i)?),
                default: Box::new(decode_hir_expression(default, i, types)?),
                err_ty,
            }
        }
        ("match", args) => {
            let (scrutinees, arms, exhaustive) =
                super::hir_expr_match::decode_match(args, i, types)?;
            K::Match {
                scrutinees,
                arms,
                exhaustive,
            }
        }
        ("ascribe", [source, target, entries]) => {
            let target = TypeId(index_number(target)?);
            if target.0 as usize >= types.type_count() {
                return Err(invalid("ascribe target type outside table"));
            }
            let entries = if matches!(entries, Sexp::Nil) {
                None
            } else {
                let ("entries", items) = index_tag(entries)? else {
                    return Err(invalid("expected entries node"));
                };
                Some(
                    items
                        .iter()
                        .map(|field| decode_object_field(field, i, types))
                        .collect::<Result<Vec<_>, _>>()?,
                )
            };
            K::Ascribe {
                source: Box::new(decode_hir_expression(source, i, types)?),
                target,
                entries,
            }
        }
        ("point-construct", [space, target, fields]) => {
            let (fields_tag, field_items) = index_tag(fields)?;
            if fields_tag != "fields" {
                return Err(invalid("expected fields list in point-construct"));
            }
            K::PointConstruct {
                space: super::hir_decl::decode_space_expr(space, i, types)?,
                target: super::hir_expr_scope::read_type(target, types)?,
                fields: field_items
                    .iter()
                    .map(|field| decode_object_field(field, i, types))
                    .collect::<Result<Vec<_>, _>>()?,
            }
        }
        ("space-specialize", [space]) => K::SpaceSpecialize {
            space: super::hir_decl::decode_space_expr(space, i, types)?,
        },
        (tag, args) => super::hir_expr_places::decode(tag, args, i, types)?,
    };
    Ok(HirExpression {
        id: HirId(index_number(&a[0])?),
        span: decode_span(&a[1])?,
        ty,
        kind,
    })
}

/// Decode a `range` node: bounds, optional step, implied-start flag, optional
/// step fact, and the inclusivity kind. A form without the fact derives it
/// from the step's presence (`Absent` without a step, `Unknown` with one).
fn decode_range(
    start: &Sexp,
    end: &Sexp,
    step: &Sexp,
    implied_start: bool,
    descending: bool,
    fact: Option<&Sexp>,
    kind: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<K, HirArtifactError> {
    let step = if matches!(step, Sexp::Nil) {
        None
    } else {
        Some(Box::new(decode_hir_expression(step, i, types)?))
    };
    let step_fact = match fact {
        None => {
            if step.is_none() {
                radix_hir::HirRangeStepFact::Absent
            } else {
                radix_hir::HirRangeStepFact::Unknown
            }
        }
        Some(Sexp::Symbol(s)) if s == "absent" => radix_hir::HirRangeStepFact::Absent,
        Some(Sexp::Symbol(s)) if s == "known-positive" => {
            radix_hir::HirRangeStepFact::KnownPositive
        }
        Some(Sexp::Symbol(s)) if s == "known-nonpositive" => {
            radix_hir::HirRangeStepFact::KnownNonpositive
        }
        Some(Sexp::Symbol(s)) if s == "unknown" => radix_hir::HirRangeStepFact::Unknown,
        _ => return Err(invalid("unknown range step fact")),
    };
    Ok(K::Range {
        start: Box::new(decode_hir_expression(start, i, types)?),
        end: Box::new(decode_hir_expression(end, i, types)?),
        step,
        step_fact,
        implied_start,
        descending,
        kind: match kind {
            Sexp::Symbol(s) if s == "inclusive" => radix_hir::HirRangeKind::Inclusive,
            Sexp::Symbol(s) if s == "exclusive" => radix_hir::HirRangeKind::Exclusive,
            _ => return Err(invalid("unknown range kind")),
        },
    })
}

fn encode_object_field(
    field: &radix_hir::HirObjectField,
    i: &Interner,
) -> Result<Sexp, HirArtifactError> {
    let key = match &field.key {
        radix_hir::HirObjectKey::Ident(symbol) => node("ident", [encode_symbol(*symbol, i)]),
        radix_hir::HirObjectKey::String(symbol) => node("string", [encode_symbol(*symbol, i)]),
        radix_hir::HirObjectKey::Computed(expr) => {
            node("computed", [encode_hir_expression(expr, i)?])
        }
        radix_hir::HirObjectKey::Spread(expr) => node("spread", [encode_hir_expression(expr, i)?]),
    };
    let value = field
        .value
        .as_ref()
        .map_or(Ok(Sexp::Nil), |expr| encode_hir_expression(expr, i))?;
    Ok(node("object-field", [key, value]))
}

fn decode_object_field(
    s: &Sexp,
    i: &mut Interner,
    types: &TypeTable,
) -> Result<radix_hir::HirObjectField, HirArtifactError> {
    let args = children(s, "object-field", 2)?;
    let key = match index_tag(&args[0])? {
        ("ident", [symbol]) => radix_hir::HirObjectKey::Ident(decode_symbol(symbol, i)?),
        ("string", [symbol]) => radix_hir::HirObjectKey::String(decode_symbol(symbol, i)?),
        ("computed", [expr]) => {
            radix_hir::HirObjectKey::Computed(decode_hir_expression(expr, i, types)?)
        }
        ("spread", [expr]) => {
            radix_hir::HirObjectKey::Spread(decode_hir_expression(expr, i, types)?)
        }
        _ => return Err(invalid("unknown object field key")),
    };
    let value = if matches!(args[1], Sexp::Nil) {
        None
    } else {
        Some(decode_hir_expression(&args[1], i, types)?)
    };
    Ok(radix_hir::HirObjectField { key, value })
}
