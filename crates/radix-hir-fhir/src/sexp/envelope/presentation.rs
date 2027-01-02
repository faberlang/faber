use super::*;

pub(in crate::sexp) fn presentation(
    v: &HirPresentation,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    let trivia = trivia_sidecar(&v.trivia, interner)?;
    let marks = v.exprs.marks.iter().copied().map(expr_mark);
    let payloads = v
        .exprs
        .payloads
        .iter()
        .map(|payload| expr_payload(payload, interner))
        .collect::<Vec<_>>();
    let converted_binders = v
        .loops
        .converted_binders
        .iter()
        .map(|binder| {
            Ok(node(
                "conv-binder",
                [
                    hir_id(binder.expr),
                    encode_def_id(binder.binder)?,
                    hir_id(binder.local_stmt),
                ],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let axis_sugar = v
        .loops
        .axis_sugar
        .iter()
        .map(|sugar| {
            let method = match sugar.method {
                HirAxisMethod::Sum => "sum",
                HirAxisMethod::Mean => "mean",
                HirAxisMethod::Max => "max",
                HirAxisMethod::Min => "min",
                HirAxisMethod::ArgMax => "argmax",
                HirAxisMethod::ArgMin => "argmin",
            };
            node(
                "axis-sugar",
                [
                    hir_id(sugar.id),
                    encode_u64(u64::from(sugar.axis)),
                    Sexp::Symbol(method.into()),
                ],
            )
        })
        .collect::<Vec<_>>();
    let scan_conversions = v
        .loops
        .scan_binder_conversions
        .iter()
        .map(|conversion| {
            Ok(node(
                "scan-conversion",
                [hir_id(conversion.expr), encode_def_id(conversion.local)?],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let range_coordinates = v
        .loops
        .range_coordinates
        .iter()
        .map(|coordinate| {
            Ok(node(
                "range-coord",
                [
                    hir_id(coordinate.expr),
                    hir_id(coordinate.stmt_id),
                    encode_def_id(coordinate.local)?,
                    encode_symbol(coordinate.name, interner),
                ],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let labeled_coordinates = v
        .loops
        .labeled_coordinates
        .iter()
        .map(|coordinate| {
            Ok(node(
                "labeled-coord",
                [
                    hir_id(coordinate.expr),
                    encode_u64(u64::from(coordinate.slot)),
                    coordinate.stmt_id.map_or(Sexp::Nil, hir_id),
                    encode_def_id(coordinate.label_local)?,
                    encode_symbol(coordinate.label, interner),
                    encode_def_id(coordinate.position_local)?,
                ],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let group_key_candidates = v
        .loops
        .group_key_candidates
        .iter()
        .map(|candidate| {
            Ok(node(
                "group-key-candidate",
                [
                    hir_id(candidate.expr),
                    encode_u64(u64::from(candidate.slot)),
                    encode_def_id(candidate.def_id)?,
                    encode_symbol(candidate.name, interner),
                ],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let discards = v
        .bindings
        .discards
        .iter()
        .map(|discard| {
            let await_form = match discard.await_form {
                HirDiscardAwait::Sync => "sync",
                HirDiscardAwait::Morphology => "morphology",
                HirDiscardAwait::Assignment => "assignment",
                HirDiscardAwait::Arrow => "arrow",
            };
            Ok(node(
                "discard",
                [
                    hir_id(discard.expr_id),
                    discard.ty.map_or(Sexp::Nil, ty_id),
                    bool_atom(discard.mutable),
                    Sexp::Symbol(await_form.into()),
                ],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let destructures = v
        .bindings
        .destructures
        .iter()
        .map(|binding| {
            let pattern = match &binding.pattern {
                HirDestructurePattern::Array { elements, rest } => node(
                    "array",
                    [
                        node(
                            "elements",
                            elements.iter().map(|element| {
                                element.map_or(Sexp::Nil, |name| encode_symbol(name, interner))
                            }),
                        ),
                        rest.map_or(Sexp::Nil, |name| encode_symbol(name, interner)),
                    ],
                ),
                HirDestructurePattern::Object { fields, rest } => node(
                    "object",
                    [
                        node(
                            "fields",
                            fields.iter().map(|(field, alias)| {
                                node(
                                    "field",
                                    [
                                        encode_symbol(*field, interner),
                                        alias.map_or(Sexp::Nil, |name| {
                                            encode_symbol(name, interner)
                                        }),
                                    ],
                                )
                            }),
                        ),
                        rest.map_or(Sexp::Nil, |name| encode_symbol(name, interner)),
                    ],
                ),
            };
            Ok(node(
                "destructure",
                [
                    node("stmts", binding.stmt_ids.iter().map(|id| hir_id(*id))),
                    bool_atom(binding.hoisted),
                    pattern,
                    bool_atom(binding.mutable),
                    bool_atom(binding.is_await),
                ],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let modifiers = v
        .bindings
        .function_modifiers
        .iter()
        .map(|modifier| {
            let kind = match modifier.kind {
                HirFunctionModifierKind::Errors => "errors",
                HirFunctionModifierKind::Options => "options",
                HirFunctionModifierKind::Exit => "exit",
            };
            Ok(node(
                "modifier",
                [encode_def_id(modifier.local)?, Sexp::Symbol(kind.into())],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let decl_marks = v
        .decls
        .marks
        .iter()
        .copied()
        .map(def_mark)
        .collect::<Result<Vec<_>, _>>()?;
    let ordo_enums = v
        .decls
        .ordo_enums
        .iter()
        .map(|enumeration| {
            Ok(node(
                "ordered-enum",
                [
                    encode_def_id(enumeration.def_id)?,
                    node(
                        "members",
                        enumeration
                            .members
                            .iter()
                            .map(|member| {
                                Ok(node(
                                    "member",
                                    [
                                        encode_def_id(member.def_id)?,
                                        match &member.value {
                                            None => Sexp::Nil,
                                            Some(HirEnumValuePresentation::Integer(n)) => {
                                                node("integer", [encode_i128(i128::from(*n))])
                                            }
                                            Some(HirEnumValuePresentation::String(symbol)) => {
                                                node("string", [encode_symbol(*symbol, interner)])
                                            }
                                        },
                                    ],
                                ))
                            })
                            .collect::<Result<Vec<_>, _>>()?,
                    ),
                ],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let variant_paths = v
        .decls
        .variant_paths
        .iter()
        .map(|path| {
            Ok(node(
                "variant-path",
                [encode_def_id(path.def_id)?, symbols(&path.path, interner)],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let authored_types = v
        .authored_types
        .iter()
        .map(|use_| {
            Ok(node(
                "authored",
                [
                    node(
                        "site",
                        [
                            owner_ref(Some(&use_.site.owner))?,
                            type_slot(&use_.site.slot),
                        ],
                    ),
                    type_form(&use_.form, interner)?,
                ],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let reduction_preludes = v
        .reduction_preludes
        .iter()
        .map(|prelude| {
            node(
                "prelude",
                [
                    hir_id(prelude.reduction),
                    node("locals", prelude.locals.iter().map(|id| hir_id(*id))),
                ],
            )
        })
        .collect::<Vec<_>>();
    let test_hooks = v
        .test_hooks
        .iter()
        .map(|hook| {
            let kind = match hook.kind {
                HirTestHookKind::Setup => "setup",
                HirTestHookKind::SetupAsync => "setup-async",
                HirTestHookKind::Teardown => "teardown",
                HirTestHookKind::TeardownAsync => "teardown-async",
            };
            Ok(node(
                "hook",
                [
                    symbols(&hook.suite_path, interner),
                    Sexp::Symbol(kind.into()),
                    bool_atom(hook.all),
                    super::hir_body::encode_hir_block(
                        &hook.body,
                        interner,
                        &|expression: &radix_hir::HirExpression| {
                            encode_hir_expression(expression, interner)
                        },
                    )?,
                    encode_span(hook.span),
                ],
            ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(node(
        "presentation",
        [
            trivia,
            node("exprs", [node("marks", marks), node("payloads", payloads)]),
            node(
                "loops",
                [
                    node("conv-binders", converted_binders),
                    node("axis-sugar", axis_sugar),
                    node("scan-conversions", scan_conversions),
                    node("range-coords", range_coordinates),
                    node("labeled-coords", labeled_coordinates),
                    node("group-key-candidates", group_key_candidates),
                ],
            ),
            node(
                "bindings",
                [
                    node("discards", discards),
                    node("destructures", destructures),
                    node("modifiers", modifiers),
                ],
            ),
            node(
                "decls",
                [
                    node("dmarks", decl_marks),
                    node("ordered-enums", ordo_enums),
                    node("variant-paths", variant_paths),
                ],
            ),
            node("authored-types", authored_types),
            node("reduction-preludes", reduction_preludes),
            node("test-hooks", test_hooks),
        ],
    ))
}

pub(in crate::sexp) fn read_presentation(
    v: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
) -> Result<HirPresentation, HirArtifactError> {
    let args = children(v, "presentation", 8)?;
    let trivia = read_trivia_sidecar(&args[0], interner)?;
    let exprs = {
        let fields = children(&args[1], "exprs", 2)?;
        let (marks_tag, marks) = index_tag(&fields[0])?;
        if marks_tag != "marks" {
            return Err(invalid("expected marks node"));
        }
        let marks = marks.iter().map(read_expr_mark).collect::<Result<_, _>>()?;
        let (payloads_tag, payloads) = index_tag(&fields[1])?;
        if payloads_tag != "payloads" {
            return Err(invalid("expected payloads node"));
        }
        let payloads = payloads
            .iter()
            .map(|payload| read_expr_payload(payload, interner))
            .collect::<Result<_, _>>()?;
        HirExprPresentation { marks, payloads }
    };
    let loops = {
        let fields = children(&args[2], "loops", 6)?;
        let read_list = |value: &Sexp| -> Result<Vec<Sexp>, HirArtifactError> {
            let (_tag, rest) = index_tag(value)?;
            Ok(rest.to_vec())
        };
        let converted_binders = read_list(&fields[0])?
            .iter()
            .map(|binder| {
                let entry = children(binder, "conv-binder", 3)?;
                Ok(HirConvertedBinder {
                    expr: read_hir_id(&entry[0])?,
                    binder: decode_def_id(&entry[1])?,
                    local_stmt: read_hir_id(&entry[2])?,
                })
            })
            .collect::<Result<_, _>>()?;
        let axis_sugar = read_list(&fields[1])?
            .iter()
            .map(|sugar| {
                let entry = children(sugar, "axis-sugar", 3)?;
                let Sexp::Symbol(method) = &entry[2] else {
                    return Err(invalid("expected axis method"));
                };
                let method = match method.as_str() {
                    "sum" => HirAxisMethod::Sum,
                    "mean" => HirAxisMethod::Mean,
                    "max" => HirAxisMethod::Max,
                    "min" => HirAxisMethod::Min,
                    "argmax" => HirAxisMethod::ArgMax,
                    "argmin" => HirAxisMethod::ArgMin,
                    _ => return Err(invalid("unknown axis method")),
                };
                Ok(HirAxisSugar {
                    id: read_hir_id(&entry[0])?,
                    axis: index_number(&entry[1])?,
                    method,
                })
            })
            .collect::<Result<_, _>>()?;
        let scan_binder_conversions = read_list(&fields[2])?
            .iter()
            .map(|conversion| {
                let entry = children(conversion, "scan-conversion", 2)?;
                Ok(HirScanBinderConversion {
                    expr: read_hir_id(&entry[0])?,
                    local: decode_def_id(&entry[1])?,
                })
            })
            .collect::<Result<_, _>>()?;
        let range_coordinates = read_list(&fields[3])?
            .iter()
            .map(|coordinate| {
                let entry = children(coordinate, "range-coord", 4)?;
                Ok(HirRangeCoordinate {
                    expr: read_hir_id(&entry[0])?,
                    stmt_id: read_hir_id(&entry[1])?,
                    local: decode_def_id(&entry[2])?,
                    name: decode_symbol(&entry[3], interner)?,
                })
            })
            .collect::<Result<_, _>>()?;
        let labeled_coordinates = read_list(&fields[4])?
            .iter()
            .map(|coordinate| {
                let entry = children(coordinate, "labeled-coord", 6)?;
                Ok(HirLabeledCoordinate {
                    expr: read_hir_id(&entry[0])?,
                    slot: u32::try_from(index_number(&entry[1])?)
                        .map_err(|_| invalid("labeled coordinate slot overflow"))?,
                    stmt_id: if matches!(&entry[2], Sexp::Nil) {
                        None
                    } else {
                        Some(read_hir_id(&entry[2])?)
                    },
                    label_local: decode_def_id(&entry[3])?,
                    label: decode_symbol(&entry[4], interner)?,
                    position_local: decode_def_id(&entry[5])?,
                })
            })
            .collect::<Result<_, _>>()?;
        let group_key_candidates = read_list(&fields[5])?
            .iter()
            .map(|candidate| {
                let entry = children(candidate, "group-key-candidate", 4)?;
                Ok(HirGroupKeyCandidate {
                    expr: read_hir_id(&entry[0])?,
                    slot: u32::try_from(index_number(&entry[1])?)
                        .map_err(|_| invalid("group key candidate slot overflow"))?,
                    def_id: decode_def_id(&entry[2])?,
                    name: decode_symbol(&entry[3], interner)?,
                })
            })
            .collect::<Result<_, _>>()?;
        HirLoopPresentation {
            control_destinations: Vec::new(),
            converted_binders,
            axis_sugar,
            scan_binder_conversions,
            range_coordinates,
            labeled_coordinates,
            group_key_candidates,
        }
    };
    let bindings = {
        let fields = children(&args[3], "bindings", 3)?;
        let read_list = |value: &Sexp| -> Result<Vec<Sexp>, HirArtifactError> {
            let (_tag, rest) = index_tag(value)?;
            Ok(rest.to_vec())
        };
        let discards = read_list(&fields[0])?
            .iter()
            .map(|discard| {
                let entry = children(discard, "discard", 4)?;
                let Sexp::Symbol(await_form) = &entry[3] else {
                    return Err(invalid("expected discard await form"));
                };
                let await_form = match await_form.as_str() {
                    "sync" => HirDiscardAwait::Sync,
                    "morphology" => HirDiscardAwait::Morphology,
                    "assignment" => HirDiscardAwait::Assignment,
                    "arrow" => HirDiscardAwait::Arrow,
                    _ => return Err(invalid("unknown discard await form")),
                };
                Ok(HirDiscardBinding {
                    expr_id: read_hir_id(&entry[0])?,
                    ty: if matches!(&entry[1], Sexp::Nil) {
                        None
                    } else {
                        Some(read_ty_id(&entry[1])?)
                    },
                    mutable: read_bool(&entry[2])?,
                    await_form,
                })
            })
            .collect::<Result<_, _>>()?;
        let destructures = read_list(&fields[1])?
            .iter()
            .map(|binding| {
                let entry = children(binding, "destructure", 5)?;
                let (stmts_tag, stmt_ids) = index_tag(&entry[0])?;
                if stmts_tag != "stmts" {
                    return Err(invalid("expected stmts node"));
                }
                let stmt_ids = stmt_ids.iter().map(read_hir_id).collect::<Result<_, _>>()?;
                let pattern = {
                    let (tag, rest) = index_tag(&entry[2])?;
                    let expected = match tag {
                        "array" | "object" => 2,
                        _ => return Err(invalid("unknown node variant")),
                    };
                    if rest.len() != expected {
                        return Err(invalid("node arity mismatch"));
                    }
                    match tag {
                        "array" => {
                            let (elements_tag, elements) = index_tag(&rest[0])?;
                            if elements_tag != "elements" {
                                return Err(invalid("expected elements node"));
                            }
                            HirDestructurePattern::Array {
                                elements: elements
                                    .iter()
                                    .map(|element| {
                                        if matches!(element, Sexp::Nil) {
                                            Ok(None)
                                        } else {
                                            Ok(Some(decode_symbol(element, interner)?))
                                        }
                                    })
                                    .collect::<Result<_, _>>()?,
                                rest: if matches!(&rest[1], Sexp::Nil) {
                                    None
                                } else {
                                    Some(decode_symbol(&rest[1], interner)?)
                                },
                            }
                        }
                        "object" => {
                            let (fields_tag, field_nodes) = index_tag(&rest[0])?;
                            if fields_tag != "fields" {
                                return Err(invalid("expected fields node"));
                            }
                            let fields = field_nodes
                                .iter()
                                .map(|field| {
                                    let pair = children(field, "field", 2)?;
                                    Ok((
                                        decode_symbol(&pair[0], interner)?,
                                        if matches!(&pair[1], Sexp::Nil) {
                                            None
                                        } else {
                                            Some(decode_symbol(&pair[1], interner)?)
                                        },
                                    ))
                                })
                                .collect::<Result<_, _>>()?;
                            HirDestructurePattern::Object {
                                fields,
                                rest: if matches!(&rest[1], Sexp::Nil) {
                                    None
                                } else {
                                    Some(decode_symbol(&rest[1], interner)?)
                                },
                            }
                        }
                        _ => return Err(invalid("unknown destructure pattern")),
                    }
                };
                Ok(HirDestructureBinding {
                    stmt_ids,
                    hoisted: read_bool(&entry[1])?,
                    pattern,
                    mutable: read_bool(&entry[3])?,
                    is_await: read_bool(&entry[4])?,
                })
            })
            .collect::<Result<_, _>>()?;
        let function_modifiers = read_list(&fields[2])?
            .iter()
            .map(|modifier| {
                let entry = children(modifier, "modifier", 2)?;
                let Sexp::Symbol(kind) = &entry[1] else {
                    return Err(invalid("expected modifier kind"));
                };
                let kind = match kind.as_str() {
                    "errors" => HirFunctionModifierKind::Errors,
                    "options" => HirFunctionModifierKind::Options,
                    "exit" => HirFunctionModifierKind::Exit,
                    _ => return Err(invalid("unknown modifier kind")),
                };
                Ok(HirFunctionModifierBinding {
                    local: decode_def_id(&entry[0])?,
                    kind,
                })
            })
            .collect::<Result<_, _>>()?;
        HirBindingPresentation {
            discards,
            destructures,
            function_modifiers,
        }
    };
    let decls = {
        let fields = children(&args[4], "decls", 3)?;
        let (marks_tag, marks) = index_tag(&fields[0])?;
        if marks_tag != "dmarks" {
            return Err(invalid("expected dmarks node"));
        }
        let marks = marks.iter().map(read_def_mark).collect::<Result<_, _>>()?;
        let (ordo_tag, ordo_enums) = index_tag(&fields[1])?;
        if ordo_tag != "ordered-enums" {
            return Err(invalid("expected ordo-enums node"));
        }
        let ordo_enums = ordo_enums
            .iter()
            .map(|enumeration| {
                let entry = children(enumeration, "ordered-enum", 2)?;
                let (members_tag, members) = index_tag(&entry[1])?;
                if members_tag != "members" {
                    return Err(invalid("expected members node"));
                }
                let members = members
                    .iter()
                    .map(|member| {
                        let pair = children(member, "member", 2)?;
                        let value = if matches!(&pair[1], Sexp::Nil) {
                            None
                        } else {
                            let (tag, rest) = index_tag(&pair[1])?;
                            let expected = match tag {
                                "integer" | "string" => 1,
                                _ => return Err(invalid("unknown node variant")),
                            };
                            if rest.len() != expected {
                                return Err(invalid("node arity mismatch"));
                            }
                            Some(match tag {
                                "integer" => HirEnumValuePresentation::Integer(read_i64(&rest[0])?),
                                "string" => HirEnumValuePresentation::String(decode_symbol(
                                    &rest[0], interner,
                                )?),
                                _ => return Err(invalid("unknown enum value")),
                            })
                        };
                        Ok(HirEnumMemberPresentation {
                            def_id: decode_def_id(&pair[0])?,
                            value,
                        })
                    })
                    .collect::<Result<_, _>>()?;
                Ok(HirEnumPresentation {
                    def_id: decode_def_id(&entry[0])?,
                    members,
                })
            })
            .collect::<Result<_, _>>()?;
        let (paths_tag, variant_paths) = index_tag(&fields[2])?;
        if paths_tag != "variant-paths" {
            return Err(invalid("expected variant-paths node"));
        }
        let variant_paths = variant_paths
            .iter()
            .map(|path| {
                let entry = children(path, "variant-path", 2)?;
                Ok(HirVariantPath {
                    def_id: decode_def_id(&entry[0])?,
                    path: read_symbols(&entry[1], interner)?,
                })
            })
            .collect::<Result<_, _>>()?;
        HirDeclPresentation {
            marks,
            ordo_enums,
            variant_paths,
        }
    };
    let authored_types = {
        let (tag, rest) = index_tag(&args[5])?;
        if tag != "authored-types" {
            return Err(invalid("expected authored-types node"));
        }
        rest.iter()
            .map(|use_| {
                let entry = children(use_, "authored", 2)?;
                let site = children(&entry[0], "site", 2)?;
                Ok(HirAuthoredTypeUse {
                    site: HirTypeSite {
                        owner: match read_owner_ref(&site[0])? {
                            Some(owner) => owner,
                            None => return Err(invalid("authored site must name an owner")),
                        },
                        slot: read_type_slot(&site[1])?,
                    },
                    form: read_type_form(&entry[1], interner, types)?,
                })
            })
            .collect::<Result<_, _>>()?
    };
    let reduction_preludes = {
        let (tag, rest) = index_tag(&args[6])?;
        if tag != "reduction-preludes" {
            return Err(invalid("expected reduction-preludes node"));
        }
        rest.iter()
            .map(|prelude| {
                let entry = children(prelude, "prelude", 2)?;
                let (locals_tag, locals) = index_tag(&entry[1])?;
                if locals_tag != "locals" {
                    return Err(invalid("expected locals node"));
                }
                let locals = locals.iter().map(read_hir_id).collect::<Result<_, _>>()?;
                Ok(HirReductionPrelude {
                    reduction: read_hir_id(&entry[0])?,
                    locals,
                })
            })
            .collect::<Result<_, _>>()?
    };
    let test_hooks = {
        let (tag, rest) = index_tag(&args[7])?;
        if tag != "test-hooks" {
            return Err(invalid("expected test-hooks node"));
        }
        rest.iter()
            .map(|hook| {
                let entry = children(hook, "hook", 5)?;
                let Sexp::Symbol(kind) = &entry[1] else {
                    return Err(invalid("expected hook kind"));
                };
                let kind = match kind.as_str() {
                    "setup" => HirTestHookKind::Setup,
                    "setup-async" => HirTestHookKind::SetupAsync,
                    "teardown" => HirTestHookKind::Teardown,
                    "teardown-async" => HirTestHookKind::TeardownAsync,
                    _ => return Err(invalid("unknown hook kind")),
                };
                let body: HirBlock = super::hir_body::decode_typed_block(
                    &entry[3],
                    interner,
                    &|value, interner| decode_hir_expression(value, interner, types),
                    types,
                )?;
                Ok(HirTestHook {
                    suite_path: read_symbols(&entry[0], interner)?,
                    kind,
                    all: read_bool(&entry[2])?,
                    body,
                    span: decode_span(&entry[4])?,
                })
            })
            .collect::<Result<_, _>>()?
    };
    Ok(HirPresentation {
        trivia,
        exprs,
        loops,
        bindings,
        decls,
        authored_types,
        reduction_preludes,
        test_hooks,
    })
}

// ---------------------------------------------------------------------------
// Resolver snapshot
// ---------------------------------------------------------------------------
