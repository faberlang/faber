use super::*;

fn hir_expr(id: u32, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span: radix_module::lexer::Span::default(),
    }
}

fn transplant(
    expr: &HirExpression,
    source_interner: &Interner,
    entry_interner: &mut Interner,
    rewrites: &HashMap<DefId, DefId>,
) -> Result<HirExpression, String> {
    let source_types = TypeTable::new();
    let mut entry_types = TypeTable::new();
    transplant_expr(
        expr,
        source_interner,
        &source_types,
        entry_interner,
        &mut entry_types,
        &mut HashMap::new(),
        None,
        rewrites,
    )
}

#[test]
fn transplant_reinterns_text_and_keeps_nested_shapes() {
    use radix_module::hir::HirArrayElement;
    let mut source = Interner::new();
    // Fill the source interner so its symbols differ from the entry's.
    let _pad = source.intern("padding");
    let text = source.intern("hello");
    let template = source.intern("tpl");
    let mut entry = Interner::new();
    let none = HashMap::new();

    let string = hir_expr(1, HirExpressionKind::Literal(HirLiteral::String(text)));
    let array = hir_expr(
        2,
        HirExpressionKind::Array(vec![
            HirArrayElement::Expr(string.clone()),
            HirArrayElement::Spread(string.clone()),
            HirArrayElement::Infer(radix_module::lexer::Span::default()),
        ]),
    );
    let out = transplant(&array, &source, &mut entry, &none).expect("array transplants");
    let HirExpressionKind::Array(elements) = &out.kind else {
        panic!("array expected")
    };
    assert_eq!(elements.len(), 3);
    let HirArrayElement::Expr(first) = &elements[0] else {
        panic!("expr element")
    };
    let HirExpressionKind::Literal(HirLiteral::String(symbol)) = &first.kind else {
        panic!("string literal")
    };
    assert_eq!(entry.resolve(*symbol), "hello");
    assert!(matches!(elements[1], HirArrayElement::Spread(_)));
    assert!(matches!(elements[2], HirArrayElement::Infer(_)));

    let tuple = hir_expr(
        3,
        HirExpressionKind::Tuple(vec![string.clone()], Some(Vec::new())),
    );
    let out = transplant(&tuple, &source, &mut entry, &none).expect("tuple transplants");
    assert!(
        matches!(out.kind, HirExpressionKind::Tuple(ref items, Some(ref args))
        if items.len() == 1 && args.is_empty())
    );

    let scriptum = hir_expr(
        4,
        HirExpressionKind::FormatCall(template, vec![string.clone()]),
    );
    let out = transplant(&scriptum, &source, &mut entry, &none).expect("scriptum transplants");
    let HirExpressionKind::FormatCall(symbol, items) = &out.kind else {
        panic!("scriptum")
    };
    assert_eq!(entry.resolve(*symbol), "tpl");
    assert_eq!(items.len(), 1);

    let nested = hir_expr(
        5,
        HirExpressionKind::FormatCall(source.intern("outer §"), vec![scriptum.clone()]),
    );
    let out = transplant(&nested, &source, &mut entry, &none).expect("nested format transplants");
    let HirExpressionKind::FormatCall(outer, items) = &out.kind else {
        panic!("outer format")
    };
    assert_eq!(entry.resolve(*outer), "outer §");
    let [inner] = items.as_slice() else {
        panic!("one nested format")
    };
    let HirExpressionKind::FormatCall(inner_template, args) = &inner.kind else {
        panic!("inner format")
    };
    assert_eq!(inner_template, symbol);
    assert!(
        matches!(args.as_slice(), [HirExpression { kind: HirExpressionKind::Literal(HirLiteral::String(sym)), .. }] if entry.resolve(*sym) == "hello")
    );

    let console = hir_expr(6, HirExpressionKind::Path(DefId(42)));
    let sink = hir_expr(
        7,
        HirExpressionKind::Field(Box::new(console), source.intern("out")),
    );
    let write = hir_expr(
        8,
        HirExpressionKind::SinkInto {
            sink: Box::new(sink),
            item: Box::new(scriptum),
        },
    );
    assert_eq!(
        transplant(&write, &source, &mut entry, &none).unwrap_err(),
        "package MIR cannot transplant const data member initializer with unsupported expression shape"
    );
}

#[test]
fn transplant_carries_static_ascription_with_object_entries() {
    use radix_module::hir::HirObjectKey;
    let mut source = Interner::new();
    let _pad = source.intern("padding");
    let key = source.intern("k");
    let skey = source.intern("sk");
    let source_types = TypeTable::new();
    let target = source_types.primitive(Primitive::Int);
    let mut entry = Interner::new();

    let one = hir_expr(1, HirExpressionKind::Literal(HirLiteral::Int(1)));
    let verte = hir_expr(
        9,
        HirExpressionKind::Ascribe {
            source: Box::new(one.clone()),
            target,
            entries: Some(vec![
                HirObjectField {
                    key: HirObjectKey::Ident(key),
                    value: Some(one.clone()),
                },
                HirObjectField {
                    key: HirObjectKey::String(skey),
                    value: None,
                },
                HirObjectField {
                    key: HirObjectKey::Computed(one.clone()),
                    value: Some(one.clone()),
                },
                HirObjectField {
                    key: HirObjectKey::Spread(one.clone()),
                    value: None,
                },
            ]),
        },
    );
    let out = transplant(&verte, &source, &mut entry, &HashMap::new()).expect("verte transplants");
    let HirExpressionKind::Ascribe {
        entries: Some(fields),
        ..
    } = &out.kind
    else {
        panic!("verte with entries")
    };
    assert_eq!(fields.len(), 4);
    assert!(matches!(&fields[0].key, HirObjectKey::Ident(s) if entry.resolve(*s) == "k"));
    assert!(matches!(&fields[1].key, HirObjectKey::String(s) if entry.resolve(*s) == "sk"));
    assert!(fields[1].value.is_none());
    assert!(matches!(fields[2].key, HirObjectKey::Computed(_)));
    assert!(matches!(fields[3].key, HirObjectKey::Spread(_)));

    // Without entries the ascription stays a plain typed conversion.
    let bare = hir_expr(
        10,
        HirExpressionKind::Ascribe {
            source: Box::new(one),
            target,
            entries: None,
        },
    );
    let out = transplant(&bare, &source, &mut entry, &HashMap::new()).expect("bare verte");
    assert!(matches!(
        out.kind,
        HirExpressionKind::Ascribe { entries: None, .. }
    ));
}

#[test]
fn transplant_carries_runtime_conversion_and_refuses_routed_ones() {
    use radix_module::hir::HirConversionTarget;
    let mut source = Interner::new();
    let _pad = source.intern("padding");
    let hint = source.intern("hex");
    let slot = source.intern("slot");
    let source_types = TypeTable::new();
    let target = source_types.primitive(Primitive::Int);
    let mut entry = Interner::new();
    let one = hir_expr(1, HirExpressionKind::Literal(HirLiteral::Int(1)));
    let site = radix_module::hir::HirStoreSite {
        kind: radix_module::hir::HirStoreKind::Declaration,
        slot: Some(slot),
        inferred_from: None,
        inferred_text: None,
    };
    let conversion = |target: HirConversionTarget, recovery: Option<Box<HirExpression>>| {
        hir_expr(
            2,
            HirExpressionKind::Conversion {
                route: None,
                source: Box::new(one.clone()),
                target,
                params: vec![hint],
                recovery,
                implicit: Some(site.clone()),
            },
        )
    };

    let typed = conversion(
        HirConversionTarget::Type(target),
        Some(Box::new(one.clone())),
    );
    let out = transplant(&typed, &source, &mut entry, &HashMap::new()).expect("typed conversion");
    let HirExpressionKind::Conversion {
        route,
        params,
        recovery,
        implicit,
        ..
    } = &out.kind
    else {
        panic!("conversion")
    };
    assert!(route.is_none());
    assert_eq!(entry.resolve(params[0]), "hex");
    assert!(recovery.is_some());
    assert_eq!(
        entry.resolve(implicit.as_ref().and_then(|s| s.slot).expect("slot")),
        "slot"
    );

    // A routed conversion names definitions of the source analysis.
    let mut routed = typed;
    if let HirExpressionKind::Conversion { route, .. } = &mut routed.kind {
        *route = Some(radix_module::hir::HirConversionRoute::Function {
            def_id: DefId(3),
            failable: false,
        });
    }
    assert!(transplant(&routed, &source, &mut entry, &HashMap::new()).is_err());
}

#[test]
fn transplant_admits_only_linked_const_paths_and_closed_shapes() {
    let source = Interner::new();
    let mut entry = Interner::new();
    let rewrites: HashMap<DefId, DefId> = [(DefId(5), DefId(500))].into();

    let linked = hir_expr(1, HirExpressionKind::Path(DefId(5)));
    let out = transplant(&linked, &source, &mut entry, &rewrites).expect("linked path");
    assert!(matches!(out.kind, HirExpressionKind::Path(DefId(500))));
    assert_eq!(out.id, HirId(1));

    let unlinked = hir_expr(2, HirExpressionKind::Path(DefId(6)));
    assert!(transplant(&unlinked, &source, &mut entry, &rewrites).is_err());

    // A path nested in an operator fails the whole initializer.
    let one = hir_expr(3, HirExpressionKind::Literal(HirLiteral::Int(1)));
    let nested = hir_expr(
        4,
        HirExpressionKind::Unary(radix_module::hir::HirUnOp::Neg, Box::new(unlinked)),
    );
    assert!(transplant(&nested, &source, &mut entry, &rewrites).is_err());

    // Reads of runtime input are not const-value shapes.
    let read = hir_expr(5, HirExpressionKind::ReadLine);
    assert!(transplant(&read, &source, &mut entry, &rewrites).is_err());

    let vacua = hir_expr(6, HirExpressionKind::Empty);
    assert!(transplant(&vacua, &source, &mut entry, &rewrites).is_ok());
    let binary = hir_expr(
        7,
        HirExpressionKind::Binary(
            radix_module::hir::HirBinOp::Add,
            Box::new(one.clone()),
            Box::new(linked),
        ),
    );
    assert!(transplant(&binary, &source, &mut entry, &rewrites).is_ok());
}

/// A range initializer never transplants: the shape fails closed instead of
/// being rebuilt, so an implied-zero range origin (`implied_start`) cannot
/// reach the entry defaulted to `false` — the word forms keep their origin
/// on the semantic HIR, FHIR artifact, and Faber re-emission seams.
#[test]
fn transplant_refuses_range_initializers_whole() {
    let source = Interner::new();
    let mut entry = Interner::new();
    let rewrites: HashMap<DefId, DefId> = HashMap::new();
    let zero = hir_expr(11, HirExpressionKind::Literal(HirLiteral::Int(0)));
    let end = hir_expr(12, HirExpressionKind::Literal(HirLiteral::Int(4)));
    for implied_start in [true, false] {
        let range = hir_expr(
            13,
            HirExpressionKind::Range {
                descending: false,
                start: Box::new(zero.clone()),
                end: Box::new(end.clone()),
                step: None,
                step_fact: radix_module::hir::HirRangeStepFact::Absent,
                kind: radix_module::hir::HirRangeKind::Exclusive,
                implied_start,
            },
        );
        let error = transplant(&range, &source, &mut entry, &rewrites).expect_err(
            "a range initializer must fail closed, not rebuild with a defaulted origin",
        );
        assert!(
            error.contains("unsupported expression shape"),
            "the refusal names the unsupported shape, got: {error}"
        );
    }
}

#[test]
fn transplant_literal_remaps_every_text_carrying_literal() {
    let mut source = Interner::new();
    let _pad = source.intern("padding");
    let text = source.intern("txt");
    let flags = source.intern("gi");
    let mut entry = Interner::new();
    let name = |literal: HirLiteral, entry: &mut Interner| match transplant_literal(
        &literal, &source, entry,
    ) {
        HirLiteral::Ascii(s) | HirLiteral::Bytes(s) => entry.resolve(s).to_owned(),
        HirLiteral::FloatText { text, value, .. } => format!("{}:{value}", entry.resolve(text)),
        HirLiteral::Regex(p, f) => format!(
            "{}/{}",
            entry.resolve(p),
            f.map(|f| entry.resolve(f).to_owned()).unwrap_or_default()
        ),
        other => format!("{other:?}"),
    };
    assert_eq!(name(HirLiteral::Ascii(text), &mut entry), "txt");
    assert_eq!(name(HirLiteral::Bytes(text), &mut entry), "txt");
    assert_eq!(
        name(HirLiteral::Regex(text, Some(flags)), &mut entry),
        "txt/gi"
    );
    assert_eq!(name(HirLiteral::Regex(text, None), &mut entry), "txt/");
    assert_eq!(
        name(
            HirLiteral::FloatText {
                value: 1.5,
                text,
                atom: None
            },
            &mut entry
        ),
        "txt:1.5"
    );
    assert_eq!(
        name(
            HirLiteral::BigInt("123456789012345678901234567890".into()),
            &mut entry
        ),
        format!(
            "{:?}",
            HirLiteral::BigInt("123456789012345678901234567890".into())
        )
    );
    assert!(matches!(
        transplant_literal(&HirLiteral::Bool(true), &source, &mut entry),
        HirLiteral::Bool(true)
    ));
    assert!(matches!(
        transplant_literal(&HirLiteral::Nil, &source, &mut entry),
        HirLiteral::Nil
    ));
}

#[test]
fn local_imported_params_digest_fails_closed() {
    let params = std::sync::Arc::new(HashMap::from([(
        DefId(1),
        vec![radix_mir_lower::lower::ImportedCallableParam {
            ty: Some(TypeId(u32::MAX)),
            optional: true,
            default: None,
        }],
    )]));
    assert!(matches!(
        local_imported_params_digest(&radix_types::TypeTable::new(), &params),
        Err(crate::ir_cache::HostMirIneligibilityReason::HasImportedFunctionParams)
    ));
}
