use super::*;

pub(super) fn trivia_owner(v: &HirTriviaOwner) -> Result<Sexp, HirArtifactError> {
    let kind = match &v.kind {
        HirTriviaOwnerKind::Item => Sexp::Symbol("item".into()),
        HirTriviaOwnerKind::Statement => Sexp::Symbol("statement".into()),
        HirTriviaOwnerKind::Member => Sexp::Symbol("member".into()),
        HirTriviaOwnerKind::UnionSharedField { ordinal } => {
            node("union-shared-field", [encode_u64(u64::from(*ordinal))])
        }
        HirTriviaOwnerKind::Entry => Sexp::Symbol("entry".into()),
        HirTriviaOwnerKind::BlockEnd => Sexp::Symbol("block-end".into()),
        HirTriviaOwnerKind::ProgramEnd => Sexp::Symbol("program-end".into()),
        HirTriviaOwnerKind::Region => Sexp::Symbol("region".into()),
        HirTriviaOwnerKind::Continuation => Sexp::Symbol("continuation".into()),
    };
    let semantic = match &v.semantic {
        Some(reference) => owner_ref(Some(reference))?,
        None => Sexp::Nil,
    };
    Ok(node("owner", [anchor(&v.id), kind, semantic]))
}

pub(super) fn read_trivia_owner(v: &Sexp) -> Result<HirTriviaOwner, HirArtifactError> {
    let args = children(v, "owner", 3)?;
    let kind = if matches!(args[1], Sexp::Symbol(_)) {
        let Sexp::Symbol(tag) = &args[1] else {
            return Err(invalid("unknown trivia owner kind"));
        };
        match tag.as_str() {
            "item" => HirTriviaOwnerKind::Item,
            "statement" => HirTriviaOwnerKind::Statement,
            "member" => HirTriviaOwnerKind::Member,
            "entry" => HirTriviaOwnerKind::Entry,
            "block-end" => HirTriviaOwnerKind::BlockEnd,
            "program-end" => HirTriviaOwnerKind::ProgramEnd,
            "region" => HirTriviaOwnerKind::Region,
            "continuation" => HirTriviaOwnerKind::Continuation,
            _ => return Err(invalid("unknown trivia owner kind")),
        }
    } else {
        let (tag, rest) = index_tag(&args[1])?;
        if tag != "union-shared-field" || rest.len() != 1 {
            return Err(invalid("unknown trivia owner kind"));
        }
        HirTriviaOwnerKind::UnionSharedField {
            ordinal: index_number(&rest[0])?,
        }
    };
    Ok(HirTriviaOwner {
        id: read_anchor(&args[0])?,
        kind,
        semantic: read_owner_ref(&args[2])?,
    })
}

pub(super) fn trivia(v: &HirTrivia, interner: &Interner) -> Sexp {
    match v {
        HirTrivia::CommentLine { text: symbol, span } => node(
            "comment",
            [encode_symbol(*symbol, interner), encode_span(*span)],
        ),
        HirTrivia::Newline { span } => node("newline", [encode_span(*span)]),
    }
}

pub(super) fn read_trivia(
    v: &Sexp,
    interner: &mut Interner,
) -> Result<HirTrivia, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    Ok(match (tag, rest) {
        ("comment", [symbol, span]) => HirTrivia::CommentLine {
            text: decode_symbol(symbol, interner)?,
            span: decode_span(span)?,
        },
        ("newline", [span]) => HirTrivia::Newline {
            span: decode_span(span)?,
        },
        _ => return Err(invalid("unexpected trivia node")),
    })
}

pub(super) fn trivia_sidecar(
    v: &HirTriviaSidecar,
    interner: &Interner,
) -> Result<Sexp, HirArtifactError> {
    let owners = v
        .owners
        .iter()
        .map(trivia_owner)
        .collect::<Result<Vec<_>, _>>()?;
    let attachments = v
        .attachments
        .iter()
        .map(|attachment| {
            node(
                "attachment",
                [
                    anchor(&attachment.anchor),
                    node(
                        "leading",
                        attachment
                            .leading
                            .iter()
                            .map(|item| trivia(item, interner))
                            .collect::<Vec<_>>(),
                    ),
                ],
            )
        })
        .collect::<Vec<_>>();
    let block_ends = v
        .block_ends
        .iter()
        .map(|end| node("block-end", [anchor(&end.id), encode_span(end.span)]))
        .collect::<Vec<_>>();
    let entry = match &v.entry {
        HirEntryPresentation::Implicit => Sexp::Symbol("implicit".into()),
        HirEntryPresentation::Explicit { start_anchor } => node(
            "explicit",
            [match start_anchor {
                Some(anchor_id) => anchor(anchor_id),
                None => Sexp::Nil,
            }],
        ),
    };
    let region = v.region.as_ref().map_or(Sexp::Nil, |region| {
        node(
            "region",
            [
                encode_symbol(region.name, interner),
                encode_span(region.span),
                match &region.anchor {
                    Some(anchor_id) => anchor(anchor_id),
                    None => Sexp::Nil,
                },
                node(
                    "doc",
                    region
                        .doc
                        .iter()
                        .map(|entry| encode_symbol(*entry, interner)),
                ),
            ],
        )
    });
    Ok(node(
        "trivia",
        [
            node("owners", owners),
            node("attachments", attachments),
            node("block-ends", block_ends),
            node(
                "program-end",
                [anchor(&v.program_end.id), encode_span(v.program_end.span)],
            ),
            entry,
            region,
        ],
    ))
}

pub(super) fn read_trivia_sidecar(
    v: &Sexp,
    interner: &mut Interner,
) -> Result<HirTriviaSidecar, HirArtifactError> {
    let args = children(v, "trivia", 6)?;
    let (tag, owners) = index_tag(&args[0])?;
    if tag != "owners" {
        return Err(invalid("expected owners node"));
    }
    let owners = owners
        .iter()
        .map(read_trivia_owner)
        .collect::<Result<_, _>>()?;
    let (tag, attachments) = index_tag(&args[1])?;
    if tag != "attachments" {
        return Err(invalid("expected attachments node"));
    }
    let attachments = attachments
        .iter()
        .map(|attachment| {
            let fields = children(attachment, "attachment", 2)?;
            let (tag, leading) = index_tag(&fields[1])?;
            if tag != "leading" {
                return Err(invalid("expected leading node"));
            }
            Ok(HirTriviaAttachment {
                anchor: read_anchor(&fields[0])?,
                leading: leading
                    .iter()
                    .map(|item| read_trivia(item, interner))
                    .collect::<Result<_, _>>()?,
            })
        })
        .collect::<Result<_, _>>()?;
    let (tag, block_ends) = index_tag(&args[2])?;
    if tag != "block-ends" {
        return Err(invalid("expected block-ends node"));
    }
    let block_ends = block_ends
        .iter()
        .map(|end| {
            let fields = children(end, "block-end", 2)?;
            Ok(HirBlockEnd {
                id: read_anchor(&fields[0])?,
                span: decode_span(&fields[1])?,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let fields = children(&args[3], "program-end", 2)?;
    let program_end = HirModuleEnd {
        id: read_anchor(&fields[0])?,
        span: decode_span(&fields[1])?,
    };
    let entry = if matches!(args[4], Sexp::Symbol(_)) {
        let Sexp::Symbol(tag) = &args[4] else {
            return Err(invalid("expected entry form"));
        };
        if tag != "implicit" {
            return Err(invalid("expected entry form"));
        }
        HirEntryPresentation::Implicit
    } else {
        let fields = children(&args[4], "explicit", 1)?;
        HirEntryPresentation::Explicit {
            start_anchor: if matches!(&fields[0], Sexp::Nil) {
                None
            } else {
                Some(read_anchor(&fields[0])?)
            },
        }
    };
    let region = if matches!(&args[5], Sexp::Nil) {
        None
    } else {
        let fields = children(&args[5], "region", 4)?;
        let (tag, doc) = index_tag(&fields[3])?;
        if tag != "doc" {
            return Err(invalid("expected doc node"));
        }
        Some(HirRegion {
            name: decode_symbol(&fields[0], interner)?,
            span: decode_span(&fields[1])?,
            anchor: if matches!(&fields[2], Sexp::Nil) {
                None
            } else {
                Some(read_anchor(&fields[2])?)
            },
            doc: doc
                .iter()
                .map(|entry| decode_symbol(entry, interner))
                .collect::<Result<_, _>>()?,
        })
    };
    Ok(HirTriviaSidecar {
        owners,
        attachments,
        block_ends,
        program_end,
        entry,
        region,
    })
}

pub(super) fn expr_mark(v: HirExprMark) -> Sexp {
    let (kind, id) = match v {
        HirExprMark::GuardIf(id) => ("guard-if", id),
        HirExprMark::SwitchExpression(id) => ("switch-expr", id),
        HirExprMark::Glyph(id) => ("glyph", id),
        HirExprMark::CoalesceEach(id) => ("coalesce-each", id),
        HirExprMark::FourthRoot(id) => ("fourth-root", id),
        HirExprMark::NumericTwin(id) => ("numeric-twin", id),
        HirExprMark::EmptyDense(id) => ("empty-dense", id),
        HirExprMark::InferredConstructor(id) => ("inferred-ctor", id),
        HirExprMark::FieldConversionAssign(id) => ("field-conv-assign", id),
        HirExprMark::FieldEquals(id) => ("field-equals", id),
        HirExprMark::ClosureThen(id) => ("closure-then", id),
        HirExprMark::ParenthesizedCall(id) => ("parenthesized-call", id),
        HirExprMark::MatchDefault(id) => ("match-default", id),
        HirExprMark::DeprecatedDebugOutput(id) => ("deprecated-debug-output", id),
    };
    node("mark", [Sexp::Symbol(kind.into()), hir_id(id)])
}

pub(super) fn read_expr_mark(v: &Sexp) -> Result<HirExprMark, HirArtifactError> {
    let args = children(v, "mark", 2)?;
    let Sexp::Symbol(kind) = &args[0] else {
        return Err(invalid("expected mark kind"));
    };
    let id = read_hir_id(&args[1])?;
    Ok(match kind.as_str() {
        "guard-if" => HirExprMark::GuardIf(id),
        "switch-expr" => HirExprMark::SwitchExpression(id),
        "glyph" => HirExprMark::Glyph(id),
        "coalesce-each" => HirExprMark::CoalesceEach(id),
        "fourth-root" => HirExprMark::FourthRoot(id),
        "numeric-twin" => HirExprMark::NumericTwin(id),
        "empty-dense" => HirExprMark::EmptyDense(id),
        "inferred-ctor" => HirExprMark::InferredConstructor(id),
        "field-conv-assign" => HirExprMark::FieldConversionAssign(id),
        "field-equals" => HirExprMark::FieldEquals(id),
        "closure-then" => HirExprMark::ClosureThen(id),
        "parenthesized-call" => HirExprMark::ParenthesizedCall(id),
        "match-default" => HirExprMark::MatchDefault(id),
        "deprecated-debug-output" => HirExprMark::DeprecatedDebugOutput(id),
        _ => return Err(invalid("unknown mark kind")),
    })
}

pub(super) fn expr_payload(v: &HirExprPayload, interner: &Interner) -> Sexp {
    match v {
        HirExprPayload::TupleLabel(access) => node(
            "tuple-label",
            [
                hir_id(access.expr_id),
                encode_symbol(access.label, interner),
            ],
        ),
        HirExprPayload::Embed(embed) => node(
            "embed",
            [hir_id(embed.expr), encode_symbol(embed.path, interner)],
        ),
        HirExprPayload::TemplateHoles(holes) => node(
            "template",
            [
                hir_id(holes.expr),
                encode_symbol(holes.template, interner),
                node(
                    "actuals",
                    holes.labeled_actuals.iter().map(|(label, slot)| {
                        node(
                            "actual",
                            [
                                encode_symbol(*label, interner),
                                encode_u64(u64::from(*slot)),
                            ],
                        )
                    }),
                ),
            ],
        ),
        HirExprPayload::IntLiteralText(lit) => node(
            "int-literal",
            [hir_id(lit.expr), encode_symbol(lit.text, interner)],
        ),
        HirExprPayload::RouteText(route) => node(
            "route-text",
            [hir_id(route.expr), encode_symbol(route.text, interner)],
        ),
    }
}

pub(super) fn read_expr_payload(
    v: &Sexp,
    interner: &mut Interner,
) -> Result<HirExprPayload, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    let expected = match tag {
        "tuple-label" | "embed" | "int-literal" | "route-text" => 2,
        "template" => 3,
        _ => return Err(invalid("unknown node variant")),
    };
    if rest.len() != expected {
        return Err(invalid("node arity mismatch"));
    }
    Ok(match tag {
        "tuple-label" => HirExprPayload::TupleLabel(HirTupleLabelAccess {
            expr_id: read_hir_id(&rest[0])?,
            label: decode_symbol(&rest[1], interner)?,
        }),
        "embed" => HirExprPayload::Embed(HirEmbed {
            expr: read_hir_id(&rest[0])?,
            path: decode_symbol(&rest[1], interner)?,
        }),
        "int-literal" => HirExprPayload::IntLiteralText(HirIntLiteralText {
            expr: read_hir_id(&rest[0])?,
            text: decode_symbol(&rest[1], interner)?,
        }),
        "route-text" => HirExprPayload::RouteText(HirRouteText {
            expr: read_hir_id(&rest[0])?,
            text: decode_symbol(&rest[1], interner)?,
        }),
        "template" => {
            let fields = children(v, "template", 3)?;
            let (actuals_tag, actuals) = index_tag(&fields[2])?;
            if actuals_tag != "actuals" {
                return Err(invalid("expected actuals node"));
            }
            let labeled = actuals
                .iter()
                .map(|actual| {
                    let entry = children(actual, "actual", 2)?;
                    Ok((
                        decode_symbol(&entry[0], interner)?,
                        index_number(&entry[1])?,
                    ))
                })
                .collect::<Result<_, _>>()?;
            HirExprPayload::TemplateHoles(HirTemplateHoles {
                expr: read_hir_id(&fields[0])?,
                template: decode_symbol(&fields[1], interner)?,
                labeled_actuals: labeled,
            })
        }
        _ => return Err(invalid("unknown expression payload")),
    })
}

pub(super) fn def_mark(v: radix_hir::HirDefMark) -> Result<Sexp, HirArtifactError> {
    let (kind, def_id) = match v {
        radix_hir::HirDefMark::AwaitAssignment(def_id) => ("await-assign", def_id),
        radix_hir::HirDefMark::YieldAwait(def_id) => ("yield-await", def_id),
        radix_hir::HirDefMark::CompileTimeLocal(def_id) => ("comptime-local", def_id),
        radix_hir::HirDefMark::KernelHead(def_id) => ("kernel-head", def_id),
        radix_hir::HirDefMark::AssociatedSize(def_id) => ("associated-size", def_id),
    };
    Ok(node(
        "dmark",
        [Sexp::Symbol(kind.into()), encode_def_id(def_id)?],
    ))
}

pub(super) fn read_def_mark(v: &Sexp) -> Result<radix_hir::HirDefMark, HirArtifactError> {
    let args = children(v, "dmark", 2)?;
    let Sexp::Symbol(kind) = &args[0] else {
        return Err(invalid("expected definition mark kind"));
    };
    let def_id = decode_def_id(&args[1])?;
    Ok(match kind.as_str() {
        "await-assign" => radix_hir::HirDefMark::AwaitAssignment(def_id),
        "yield-await" => radix_hir::HirDefMark::YieldAwait(def_id),
        "comptime-local" => radix_hir::HirDefMark::CompileTimeLocal(def_id),
        "kernel-head" => radix_hir::HirDefMark::KernelHead(def_id),
        "associated-size" => radix_hir::HirDefMark::AssociatedSize(def_id),
        _ => return Err(invalid("unknown definition mark kind")),
    })
}

pub(super) fn type_slot(v: &HirTypeSlot) -> Sexp {
    match v {
        HirTypeSlot::Declared => node("declared", []),
        HirTypeSlot::AliasBody => node("alias-body", []),
        HirTypeSlot::Parameter(n) => node("parameter", [encode_u64(u64::from(*n))]),
        HirTypeSlot::Return => node("return", []),
        HirTypeSlot::Error => node("error", []),
        HirTypeSlot::Field(n) => node("field", [encode_u64(u64::from(*n))]),
        HirTypeSlot::AnnotationField { annotation, field } => node(
            "annotation-field",
            [
                encode_u64(u64::from(*annotation)),
                encode_u64(u64::from(*field)),
            ],
        ),
        HirTypeSlot::ClosureParameter(n) => node("closure-parameter", [encode_u64(u64::from(*n))]),
        HirTypeSlot::TupleTypeArgument(n) => {
            node("tuple-type-argument", [encode_u64(u64::from(*n))])
        }
        HirTypeSlot::AscriptionTarget => node("ascription-target", []),
        HirTypeSlot::ConversionTarget => node("conversion-target", []),
        HirTypeSlot::TypedZero => node("typed-zero", []),
        HirTypeSlot::TypeCheckTarget => node("type-check-target", []),
        HirTypeSlot::PatternType => node("pattern-type", []),
        HirTypeSlot::DiscardBinding => node("discard-binding", []),
    }
}

pub(super) fn read_type_slot(v: &Sexp) -> Result<HirTypeSlot, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    let expected = match tag {
        "parameter" | "field" | "closure-parameter" | "tuple-type-argument" => 1,
        "annotation-field" => 2,
        "declared" | "alias-body" | "return" | "error" | "ascription-target"
        | "conversion-target" | "typed-zero" | "type-check-target" | "pattern-type"
        | "discard-binding" => 0,
        _ => return Err(invalid("unknown node variant")),
    };
    if rest.len() != expected {
        return Err(invalid("node arity mismatch"));
    }
    let slot = match tag {
        "declared" => HirTypeSlot::Declared,
        "alias-body" => HirTypeSlot::AliasBody,
        "parameter" => HirTypeSlot::Parameter(index_number(&rest[0])?),
        "return" => HirTypeSlot::Return,
        "error" => HirTypeSlot::Error,
        "field" => HirTypeSlot::Field(index_number(&rest[0])?),
        "annotation-field" => HirTypeSlot::AnnotationField {
            annotation: index_number(&rest[0])?,
            field: index_number(&rest[1])?,
        },
        "closure-parameter" => HirTypeSlot::ClosureParameter(index_number(&rest[0])?),
        "tuple-type-argument" => HirTypeSlot::TupleTypeArgument(index_number(&rest[0])?),
        "ascription-target" => HirTypeSlot::AscriptionTarget,
        "conversion-target" => HirTypeSlot::ConversionTarget,
        "typed-zero" => HirTypeSlot::TypedZero,
        "type-check-target" => HirTypeSlot::TypeCheckTarget,
        "pattern-type" => HirTypeSlot::PatternType,
        "discard-binding" => HirTypeSlot::DiscardBinding,
        _ => return Err(invalid("unknown type slot")),
    };
    Ok(slot)
}

pub(super) fn range_bound(v: &HirRangeBound, interner: &Interner) -> Sexp {
    match v {
        HirRangeBound::Literal(spelling) => node("literal", [text(spelling)]),
        HirRangeBound::Unbounded { negative } => node("unbounded", [bool_atom(*negative)]),
        HirRangeBound::Name { name, lifted } => {
            node("name", [encode_symbol(*name, interner), bool_atom(*lifted)])
        }
        HirRangeBound::Affine {
            name,
            lifted,
            offset,
        } => node(
            "affine",
            [
                encode_symbol(*name, interner),
                bool_atom(*lifted),
                encode_i128(*offset),
            ],
        ),
    }
}

pub(super) fn read_range_bound(
    v: &Sexp,
    interner: &mut Interner,
) -> Result<HirRangeBound, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    Ok(match (tag, rest) {
        ("literal", [spelling]) => HirRangeBound::Literal(read_text(spelling)?),
        ("unbounded", [negative]) => HirRangeBound::Unbounded {
            negative: read_bool(negative)?,
        },
        ("name", [name, lifted]) => HirRangeBound::Name {
            name: decode_symbol(name, interner)?,
            lifted: read_bool(lifted)?,
        },
        ("affine", [name, lifted, offset]) => HirRangeBound::Affine {
            name: decode_symbol(name, interner)?,
            lifted: read_bool(lifted)?,
            offset: decode_i128(offset)?,
        },
        _ => return Err(invalid("unknown range bound")),
    })
}

pub(super) fn type_form(v: &HirTypeForm, interner: &Interner) -> Result<Sexp, HirArtifactError> {
    let head = match &v.head {
        HirTypeFormHead::Semantic(level) => node("semantic", [encode_u64(u64::from(level.0))]),
        HirTypeFormHead::Named { def_id, path } => node(
            "named",
            [
                encode_def_id(*def_id)?,
                node(
                    "path",
                    path.iter().map(|segment| encode_symbol(*segment, interner)),
                ),
            ],
        ),
        HirTypeFormHead::ImportedAlias { path } => node(
            "imported-alias",
            [node(
                "path",
                path.iter().map(|segment| encode_symbol(*segment, interner)),
            )],
        ),
        HirTypeFormHead::Infer => Sexp::Symbol("infer".into()),
        HirTypeFormHead::UnionHole => Sexp::Symbol("union-hole".into()),
    };
    let args = v
        .args
        .iter()
        .map(|arg| {
            Ok(match arg {
                HirTypeFormArg::Type(form) => node("type", [type_form(form, interner)?]),
                HirTypeFormArg::Size(id) => node("size", [encode_u64(u64::from(id.0))]),
                HirTypeFormArg::Name(name) => node("name", [encode_symbol(*name, interner)]),
                HirTypeFormArg::Range(range) => node(
                    "range",
                    [
                        range_bound(&range.lo, interner),
                        range_bound(&range.hi, interner),
                        bool_atom(range.inclusive),
                    ],
                ),
                HirTypeFormArg::Policy(policy) => {
                    node("policy", [encode_generic_policy_arg(policy, interner)])
                }
                HirTypeFormArg::Space(space) => node(
                    "space",
                    [crate::sexp::hir_decl::encode_space_expr(space, interner)?],
                ),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(node(
        "form",
        [
            ty_id(v.ty),
            head,
            node("args", args),
            v.label
                .map_or(Sexp::Nil, |label| encode_symbol(label, interner)),
        ],
    ))
}

pub(super) fn read_type_form(
    v: &Sexp,
    interner: &mut Interner,
    types: &radix_types::TypeTable,
) -> Result<HirTypeForm, HirArtifactError> {
    let args = children(v, "form", 4)?;
    let head = if matches!(args[1], Sexp::Symbol(_)) {
        let Sexp::Symbol(tag) = &args[1] else {
            return Err(invalid("expected type form head"));
        };
        match tag.as_str() {
            "infer" => HirTypeFormHead::Infer,
            "union-hole" => HirTypeFormHead::UnionHole,
            _ => return Err(invalid("expected type form head")),
        }
    } else {
        let (tag, rest) = index_tag(&args[1])?;
        let expected = match tag {
            "semantic" | "imported-alias" => 1,
            "named" => 2,
            _ => return Err(invalid("unknown node variant")),
        };
        if rest.len() != expected {
            return Err(invalid("node arity mismatch"));
        }
        match tag {
            "semantic" => HirTypeFormHead::Semantic(TypeFormLevel(
                u8::try_from(decode_u64(&rest[0])?)
                    .map_err(|_| invalid("type form level overflow"))?,
            )),
            "named" => {
                let fields = children(&args[1], "named", 2)?;
                let (path_tag, segments) = index_tag(&fields[1])?;
                if path_tag != "path" {
                    return Err(invalid("expected path node"));
                }
                HirTypeFormHead::Named {
                    def_id: decode_def_id(&fields[0])?,
                    path: segments
                        .iter()
                        .map(|segment| decode_symbol(segment, interner))
                        .collect::<Result<_, _>>()?,
                }
            }
            "imported-alias" => {
                let fields = children(&args[1], "imported-alias", 1)?;
                let (path_tag, segments) = index_tag(&fields[0])?;
                if path_tag != "path" {
                    return Err(invalid("expected path node"));
                }
                HirTypeFormHead::ImportedAlias {
                    path: segments
                        .iter()
                        .map(|segment| decode_symbol(segment, interner))
                        .collect::<Result<_, _>>()?,
                }
            }
            _ => return Err(invalid("expected type form head")),
        }
    };
    let (args_tag, arg_nodes) = index_tag(&args[2])?;
    if args_tag != "args" {
        return Err(invalid("expected args node"));
    }
    let children_args = arg_nodes
        .iter()
        .map(|arg| {
            let (tag, rest) = index_tag(arg)?;
            let expected = match tag {
                "type" | "size" | "name" | "policy" | "space" => 1,
                "range" => 3,
                _ => return Err(invalid("unknown node variant")),
            };
            if rest.len() != expected {
                return Err(invalid("node arity mismatch"));
            }
            Ok(match tag {
                "type" => {
                    HirTypeFormArg::Type(Box::new(read_type_form(&rest[0], interner, types)?))
                }
                "size" => HirTypeFormArg::Size(IndexId(index_number(&rest[0])?)),
                "name" => HirTypeFormArg::Name(decode_symbol(&rest[0], interner)?),
                "range" => HirTypeFormArg::Range(HirRangeArgument {
                    lo: read_range_bound(&rest[0], interner)?,
                    hi: read_range_bound(&rest[1], interner)?,
                    inclusive: read_bool(&rest[2])?,
                }),
                "policy" => HirTypeFormArg::Policy(decode_generic_policy_arg(&rest[0], interner)?),
                "space" => HirTypeFormArg::Space(Box::new(
                    crate::sexp::hir_decl::decode_space_expr(&rest[0], interner, types)?,
                )),
                _ => return Err(invalid("unknown type form argument")),
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(HirTypeForm {
        ty: read_ty_id(&args[0])?,
        head,
        args: children_args,
        label: if matches!(&args[3], Sexp::Nil) {
            None
        } else {
            Some(decode_symbol(&args[3], interner)?)
        },
    })
}
