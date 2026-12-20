use super::*;
use radix_hir::*;
use radix_lexer::{Span, Token, TokenKind};
use radix_syntax::{CallablePosture, FieldModifier, GenericParamKind, Visibility};
use radix_types::{TypeId, TypeTable};

fn expression(id: u32) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(u64::from(id))),
        ty: Some(TypeId(0)),
        span: Span { start: 0, end: 2 },
    }
}
fn block() -> HirBlock {
    HirBlock {
        statements: vec![HirStatement {
            id: HirId(90),
            kind: HirStatementKind::Expr(expression(91)),
            span: Span { start: 0, end: 2 },
        }],
        expr: Some(Box::new(expression(92))),
        span: Span { start: 0, end: 2 },
        discipline: Default::default(),
        breakable: None,
        end: None,
    }
}
fn sexp_module_fixture() -> (HirModule, Interner) {
    let mut i = Interner::new();
    let name = i.intern_raw("name");
    let family = i.intern_raw("metadata");
    let span = Span { start: 0, end: 2 };
    let def = |n| DefId(USER_DEF_ID_BASE + n);
    let annotation = HirAnnotation {
        family,
        fields: vec![HirAnnotationField {
            name,
            value: HirAnnotationValue::Expr(Box::new(expression(80))),
            span,
        }],
        raw_args: vec![Token::new(TokenKind::Ident(name), span)],
        has_unpromoted_args: true,
        brace_authored: false,
        contract_id: Some(def(7)),
        span,
    };
    let param = HirParam {
        def_id: def(8),
        name,
        ty: TypeId(0),
        mode: HirParamMode::Ref,
        optional: true,
        sponte: true,
        default: Some(expression(81)),
        span,
    };
    let type_param = HirTypeParam {
        def_id: def(16),
        kind: GenericParamKind::Type,
        name,
        span,
        constraint: HirTypeParamConstraint::Any,
        default: None,
        domain: None,
    };
    let function = HirFunction {
        name,
        type_params: vec![type_param],
        params: vec![param.clone()],
        cli_args: Some(param.clone()),
        ret_ty: Some(TypeId(0)),
        err_ty: None,
        body: Some(block()),
        posture: CallablePosture::AsyncStream,
        is_async: true,
        is_generator: true,
        is_capturing: false,
        is_pure: true,
        is_readonly: true,
        is_static: false,
        is_arena: false,
        is_kernel: true,
        test: Some(HirTestMetadata {
            is_async: true,
            hook_bodies: vec![(HirTestBodyBoundary { start: 0, end: 1 }, true)],
            name,
            suite_path: vec![family],
            modifiers: vec![HirTestModifier::Skip(name), HirTestModifier::Repeat(4)],
            case_body: Some(HirTestBodyBoundary { start: 0, end: 1 }),
            span,
        }),
        field_walk_template: true,
        field_walk_instance: false,
    };
    let items = vec![
        HirItemKind::Function(Box::new(function.clone())),
        HirItemKind::Struct(HirStruct {
            name,
            type_params: vec![],
            fields: vec![HirField {
                def_id: def(9),
                name,
                ty: TypeId(0),
                modifier: Some(FieldModifier::Const),
                sponte: true,
                annotations: vec![annotation.clone()],
                init: Some(expression(82)),
                span,
            }],
            methods: vec![HirMethod {
                def_id: def(10),
                func: function,
                annotations: vec![annotation.clone()],
                receiver: HirReceiver::MutRef,
                span,
            }],
            implements: vec![ContractRef {
                contract: def(11),
                args: vec![TypeId(0)],
            }],
        }),
        HirItemKind::Enum(HirEnum {
            name,
            type_params: vec![],
            commune_fields: vec![HirVariantField {
                name,
                ty: TypeId(0),
                span,
            }],
            variants: vec![HirVariant {
                def_id: def(12),
                name,
                fields: vec![],
                span,
            }],
        }),
        HirItemKind::Interface(HirInterface {
            name,
            type_params: vec![],
            sizes: vec![HirInterfaceSize {
                def_id: def(13),
                annotations: vec![annotation.clone()],
                name,
                span,
            }],
            methods: vec![HirInterfaceMethod {
                def_id: def(14),
                availability: vec![HirAvailability::NotYet {
                    target: Some(name),
                    reason: None,
                }],
                name,
                params: vec![param],
                ret_ty: Some(TypeId(0)),
                err_ty: None,
                posture: CallablePosture::SyncFinite,
                is_capturing: false,
                is_pure: true,
                is_readonly: false,
                is_static: true,
                span,
            }],
        }),
        HirItemKind::TypeAlias(HirTypeAlias {
            name,
            type_params: vec![],
            ty: TypeId(0),
        }),
        HirItemKind::Schema(HirSchema {
            name,
            columns: vec![HirSchemaColumn {
                name,
                source: family,
                ty: TypeId(0),
                nullable: true,
                order: 0,
            }],
        }),
        HirItemKind::Constant(HirConst {
            name,
            ty: Some(TypeId(0)),
            value: expression(83),
            mutable: false,
            is_await: false,
            statica: Some(HirStatic {
                authored: Some(Box::new(expression(84))),
                size_decl: true,
            }),
        }),
        HirItemKind::Import(HirImport {
            path: name,
            visibility: Visibility::Public,
            items: vec![HirImportItem {
                def_id: def(15),
                name,
                alias: Some(family),
            }],
            selective: true,
            target: Some(name),
        }),
    ]
    .into_iter()
    .enumerate()
    .map(|(n, kind)| HirItem {
        id: HirId(n as u32 + 1),
        def_id: def(n as u32 + 20),
        annotations: vec![annotation.clone()],
        kind,
        span,
    })
    .collect();
    (
        HirModule {
            items,
            entry: Some(block()),
            entry_annotations: vec![annotation],
            entry_args_name: Some(name),
            entry_is_async: true,
        },
        i,
    )
}
#[test]
fn sexp_route_head_external_fields_roundtrip() {
    for head in [false, true] {
        for external in [false, true] {
            let (mut module, mut source) = sexp_module_fixture();
            let span = Span { start: 0, end: 2 };
            let annotation = HirAnnotation {
                family: source.intern_raw(radix_syntax::AnnotationFamily::Route.canonical_name()),
                fields: [("head", head), ("external", external)]
                    .into_iter()
                    .map(|(name, value)| HirAnnotationField {
                        name: source.intern_raw(name),
                        value: HirAnnotationValue::Bool(value),
                        span,
                    })
                    .collect(),
                raw_args: vec![],
                has_unpromoted_args: false,
                brace_authored: false,
                contract_id: None,
                span,
            };
            module.items[0].annotations = vec![annotation];
            let wire = encode_hir_module(&module, &source).unwrap();
            let wire = parse_text(&wire.to_string_compact()).unwrap();
            let mut destination = Interner::new();
            destination.intern_raw("unrelated");
            let decoded = decode_hir_module(
                &wire,
                &mut destination,
                &TypeTable::new(),
                &ModuleSideTables::default(),
            )
            .unwrap();
            let annotation = &decoded.items[0].annotations[0];
            assert_eq!(annotation.fields.len(), 2);
            for (field, (name, value)) in annotation
                .fields
                .iter()
                .zip([("head", head), ("external", external)])
            {
                assert_eq!(destination.resolve(field.name), name);
                assert_eq!(field.value, HirAnnotationValue::Bool(value));
            }
            assert_eq!(annotation.is_route_head_form(&destination), head);
            assert_eq!(annotation.is_route_external(&destination), external);
        }
    }
}

#[test]
fn sexp_module_roundtrip_and_references() {
    let (mut module, mut source) = sexp_module_fixture();
    let wire = encode_hir_module(&module, &source).unwrap();
    let same_symbols = decode_hir_module(
        &wire,
        &mut source,
        &TypeTable::new(),
        &ModuleSideTables::default(),
    )
    .unwrap();
    for ann in &mut module.entry_annotations {
        ann.raw_args.clear();
    }
    for item in &mut module.items {
        for ann in &mut item.annotations {
            ann.raw_args.clear();
        }
        match &mut item.kind {
            HirItemKind::Struct(s) => {
                for f in &mut s.fields {
                    for a in &mut f.annotations {
                        a.raw_args.clear();
                    }
                }
                for m in &mut s.methods {
                    for a in &mut m.annotations {
                        a.raw_args.clear();
                    }
                }
            }
            HirItemKind::Interface(s) => {
                for size in &mut s.sizes {
                    for a in &mut size.annotations {
                        a.raw_args.clear();
                    }
                }
            }
            _ => {}
        }
    }
    assert_eq!(same_symbols, module);
    let wire = parse_text(&wire.to_string_compact()).unwrap();
    let mut destination = Interner::new();
    destination.intern_raw("unrelated");
    let decoded = decode_hir_module(
        &wire,
        &mut destination,
        &TypeTable::new(),
        &ModuleSideTables {
            discard_binding_exprs: &[
                HirId(1),
                HirId(81),
                HirId(84),
                HirId(90),
                HirId(91),
                HirId(80),
            ],
            ..ModuleSideTables::default()
        },
    )
    .unwrap();
    assert_eq!(encode_hir_module(&decoded, &destination).unwrap(), wire);
    assert!(decoded.entry_annotations[0].raw_args.is_empty());
    assert!(decoded.items[0].annotations[0].raw_args.is_empty());
    assert!(decoded.entry_is_async);
    assert!(matches!(
        decode_hir_module(
            &wire,
            &mut destination,
            &TypeTable::new(),
            &ModuleSideTables {
                discard_binding_exprs: &[HirId(89)],
                ..ModuleSideTables::default()
            }
        ),
        Err(HirArtifactError::DanglingIndex {
            kind: "HirId",
            index: 89,
            ..
        })
    ));
}
#[test]
fn sexp_module_rejects_malformed_nested_nodes() {
    let (module, source) = sexp_module_fixture();
    let wire = encode_hir_module(&module, &source).unwrap();
    let mut symbols = Interner::new();
    let types = TypeTable::new();
    let mut corrupt = wire.clone();
    let Sexp::List(ref mut root) = corrupt else {
        panic!()
    };
    let Sexp::List(ref mut items) = root[1] else {
        panic!()
    };
    let Sexp::List(ref mut item) = items[2] else {
        panic!()
    };
    let Sexp::List(ref mut structure) = item[4] else {
        panic!()
    };
    let Sexp::List(ref mut fields) = structure[3] else {
        panic!()
    };
    let Sexp::List(ref mut field) = fields[1] else {
        panic!()
    };
    field[3] = Sexp::Uint(u64::MAX);
    assert!(
        decode_hir_module(&corrupt, &mut symbols, &types, &ModuleSideTables::default()).is_err()
    );
    // Removing a declaration also removes the retained authored initializer's
    // nested ID; references must be checked after reconstructing the module.
    let mut missing = wire.clone();
    let Sexp::List(ref mut root) = missing else {
        panic!()
    };
    let Sexp::List(ref mut items) = root[1] else {
        panic!()
    };
    items.remove(7);
    assert!(matches!(
        decode_hir_module(
            &missing,
            &mut symbols,
            &types,
            &ModuleSideTables {
                discard_binding_exprs: &[HirId(84)],
                ..ModuleSideTables::default()
            }
        ),
        Err(HirArtifactError::DanglingIndex {
            kind: "HirId",
            index: 84,
            ..
        })
    ));
    let mut corrupt = wire;
    let Sexp::List(ref mut root) = corrupt else {
        panic!()
    };
    root[5] = Sexp::Uint(1);
    assert!(
        decode_hir_module(&corrupt, &mut symbols, &types, &ModuleSideTables::default()).is_err()
    );
}

#[test]
fn sexp_module_empty_entry_roundtrip() {
    let mut i = Interner::new();
    let module = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let wire = encode_hir_module(&module, &i).unwrap();
    assert_eq!(
        decode_hir_module(
            &wire,
            &mut i,
            &TypeTable::new(),
            &ModuleSideTables::default()
        )
        .unwrap(),
        module
    );
    assert!(matches!(
        decode_hir_module(
            &wire,
            &mut i,
            &TypeTable::new(),
            &ModuleSideTables {
                discard_binding_exprs: &[HirId(0)],
                ..ModuleSideTables::default()
            }
        ),
        Err(HirArtifactError::DanglingIndex {
            kind: "HirId",
            index: 0,
            ..
        })
    ));
}

#[test]
fn sexp_module_aggregate_nested_references() {
    let (mut module, mut symbols) = sexp_module_fixture();
    let field = symbols.intern_raw("aggregate-field");
    let mut tuple = expression(200);
    let mut array = expression(201);
    let mut structure = expression(202);
    structure.kind =
        HirExpressionKind::Struct(DefId(USER_DEF_ID_BASE + 1), vec![(field, expression(203))]);
    array.kind = HirExpressionKind::Array(vec![HirArrayElement::Spread(structure)]);
    tuple.kind = HirExpressionKind::Tuple(vec![array], None);
    module.entry.as_mut().unwrap().expr = Some(Box::new(tuple));
    let wire = encode_hir_module(&module, &symbols).unwrap();
    let types = TypeTable::new();
    decode_hir_module(
        &wire,
        &mut symbols,
        &types,
        &ModuleSideTables {
            discard_binding_exprs: &[HirId(203)],
            ..ModuleSideTables::default()
        },
    )
    .unwrap();
    assert!(matches!(
        decode_hir_module(
            &wire,
            &mut symbols,
            &types,
            &ModuleSideTables {
                discard_binding_exprs: &[HirId(204)],
                ..ModuleSideTables::default()
            }
        ),
        Err(HirArtifactError::DanglingIndex {
            kind: "HirId",
            index: 204,
            ..
        })
    ));
}

#[test]
fn sexp_function_is_arena_roundtrips_and_rejects_short_flags() {
    let (module, mut symbols) = sexp_module_fixture();
    let types = TypeTable::new();
    for is_arena in [false, true] {
        let mut module = module.clone();
        if let HirItemKind::Function(ref mut func) = module.items[0].kind {
            func.is_arena = is_arena;
        }
        let wire = encode_hir_module(&module, &symbols).expect("encode module");
        let decoded = decode_hir_module(&wire, &mut symbols, &types, &ModuleSideTables::default())
            .expect("decode module");
        let HirItemKind::Function(func) = &decoded.items[0].kind else {
            panic!("expected function item");
        };
        assert_eq!(func.is_arena, is_arena);
        assert!(func.is_async);
        assert!(func.is_generator);
        assert!(!func.is_capturing);
        assert!(func.is_pure);
        assert!(func.is_readonly);
        assert!(!func.is_static);
        assert!(func.is_kernel);
        assert!(func.field_walk_template);
        assert!(!func.field_walk_instance);
    }

    let mut short_wire = encode_hir_module(&module, &symbols).expect("encode module");
    fn truncate_first_flags(v: &mut Sexp) -> bool {
        let Sexp::List(items) = v else {
            return false;
        };
        if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "flags") && items.len() == 11 {
            items.pop();
            return true;
        }
        items.iter_mut().any(truncate_first_flags)
    }
    assert!(truncate_first_flags(&mut short_wire));
    assert!(matches!(
        decode_hir_module(
            &short_wire,
            &mut symbols,
            &types,
            &ModuleSideTables::default()
        ),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
}
