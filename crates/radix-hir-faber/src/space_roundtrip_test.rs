//! Round-trip formatting and locale conversion tests for computational spaces,
//! axes, constraints, `∴` expression methods, point types/constructors, and
//! derived space algebra (#3031).

use crate::{FaberCodegen, FormatStyle, KeywordSurface, TypeBindingKind, wrap_faber_source};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirObjectField, HirObjectKey, HirSpaceConstraint, HirSpaceExpr, HirSpaceExprKind,
};
use radix_lexer::{Interner, KeywordId, Span, TokenKind, lex_with_locale_pack};
use radix_semantic::locale::{
    KeywordSurface as PackSurface, LocalePack, workspace_locale_pack_path,
};
use radix_syntax::{CallablePosture, GenericParamKind, SpaceBinOp, SpaceConstraintPolarity};
use radix_types::{AppliedArg, IndexExpr, Primitive, SpaceRef, TypeTable, USER_DEF_ID_BASE};

struct Surface<'a>(PackSurface<'a>);

impl KeywordSurface for Surface<'_> {
    fn keyword(&self, kind: TokenKind) -> &str {
        self.0.keyword(kind)
    }

    fn contextual_keyword(&self, id: KeywordId) -> &str {
        self.0.contextual_keyword(id)
    }

    fn preserve_template_application_sugar(&self) -> bool {
        self.0.preserve_template_application_sugar()
    }

    fn intrinsic_surface(&self, canonical: &str) -> Option<String> {
        self.0.intrinsic_surface(canonical).map(str::to_owned)
    }

    fn type_surface(&self, kind: TypeBindingKind) -> &str {
        self.0.type_surface(kind)
    }
}

fn load_pack(locale: &str) -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("locale pack")
}

#[test]
fn field_type_roundtrips_layout_and_specialized_domain_in_both_locales() {
    let source = r#"
space Patch<size Side> {
    axis unsigned edge ∈ exclusive Side
}

space Other {
    axis unsigned edge ∈ exclusive 4
}

fn fields(field<Patch<size 4>, f32> a, field<Other, f32, via masked> b, field<Other, f32, via compact> c) → void {}
"#;
    let (en, _, _) = analyze_and_emit(source, "en", "en", FormatStyle::Preserve);
    let (la, _, _) = analyze_and_emit(source, "en", "la", FormatStyle::Preserve);
    assert!(en.contains("field<Patch<size 4>, f32>"), "{en}");
    assert!(en.contains("field<Other, f32, via masked>"), "{en}");
    assert!(en.contains("field<Other, f32, via compact>"), "{en}");
    assert!(la.contains("ager<Patch<magnitudo 4>, f32>"), "{la}");
    assert!(la.contains("ager<Other, f32, via masked>"), "{la}");
    assert!(la.contains("ager<Other, f32, via compact>"), "{la}");
    let (again, _, _) = analyze_and_emit(&la, "la", "en", FormatStyle::Preserve);
    assert_eq!(en, again);
}

#[test]
fn generic_field_signature_retains_domain_reference_in_both_locales() {
    let source = r#"
space Patch<size N> {
    axis unsigned edge ∈ exclusive N
}

fn consume<size N>(field<Patch<size N>, f32> a, field<Patch<size N>, f32, via masked> b) → void {}
"#;
    let (en, _, _) = analyze_and_emit(source, "en", "en", FormatStyle::Preserve);
    let (la, _, _) = analyze_and_emit(source, "en", "la", FormatStyle::Preserve);
    assert!(en.contains("field<Patch<size N>, f32>"), "{en}");
    assert!(en.contains("field<Patch<size N>, f32, via masked>"), "{en}");
    assert!(la.contains("ager<Patch<magnitudo N>, f32>"), "{la}");
    assert!(
        la.contains("ager<Patch<magnitudo N>, f32, via masked>"),
        "{la}"
    );
    let (again, _, _) = analyze_and_emit(&la, "la", "en", FormatStyle::Preserve);
    assert_eq!(en, again);
}

#[test]
fn field_type_head_is_localized_and_layout_is_checked() {
    for (locale, head, wrong) in [("en", "field", "ager"), ("la", "ager", "field")] {
        let pack = load_pack(locale);
        let function = if locale == "en" { "fn" } else { "functio" };
        for suffix in ["via invalid", "via"] {
            let bad = format!("{function} f({head}<A, f32, {suffix}> x) {{}}\n");
            let parsed = radix_parser::parse(lex_with_locale_pack(&bad, &pack));
            assert!(
                parsed.errors.iter().any(|e| e.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::FieldLayoutInvalid)),
                "{:?}",
                parsed.errors
            );
        }
        for args in ["", "A", "A,"] {
            let missing = format!("{function} f({head}<{args}> x) {{}}\n");
            let parsed = radix_parser::parse(lex_with_locale_pack(&missing, &pack));
            assert!(
                !parsed.success(),
                "missing field argument accepted: {missing}"
            );
        }
        let annotation = if locale == "en" {
            "@ annotation { target = field }\nclass Meta {}"
        } else {
            "@ annotatio { target = field }\ngenus Meta {}"
        };
        let parsed = radix_parser::parse(lex_with_locale_pack(annotation, &pack));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let space = if locale == "en" { "space" } else { "spatium" };
        let foreign = format!("{space} A {{}}\n{function} f({wrong}<A, f32> x) {{}}\n");
        let mut parsed = radix_parser::parse(lex_with_locale_pack(&foreign, &pack));
        if parsed.success() {
            let mut config = radix_semantic::PassConfig::base();
            config.locale_pack = Some(pack);
            let analysis = radix_semantic::analyze(
                parsed.program.as_ref().unwrap(),
                &config,
                &mut parsed.interner,
            );
            assert!(!analysis.success(), "wrong locale accepted: {foreign}");
        }
    }
}

fn analyze_and_emit(
    source: &str,
    from_locale: &str,
    to_locale: &str,
    style: FormatStyle,
) -> (String, radix_hir::HirModule, Interner) {
    let from_pack = load_pack(from_locale);
    let to_pack = load_pack(to_locale);
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &from_pack));
    assert!(
        parsed.success(),
        "parse failed ({from_locale}): {:?}\n{source}",
        parsed.errors
    );
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(from_pack);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(
        analysis.success(),
        "analysis failed ({from_locale}): {:?}\n{source}",
        analysis.diagnostics
    );
    let surface = Surface(PackSurface::locale(&to_pack));
    let hir = analysis.hir.expect("hir");
    let code = FaberCodegen::new(&analysis.types, &parsed.interner)
        .with_format_style(style)
        .generate(&hir, &analysis.presentation, &surface)
        .expect("codegen")
        .code;
    (code, hir, parsed.interner)
}

fn space_expr_shape(interner: &Interner, expr: &HirSpaceExpr) -> String {
    match &expr.kind {
        HirSpaceExprKind::Named { path, .. } => path
            .iter()
            .map(|sym| interner.resolve(*sym))
            .collect::<Vec<_>>()
            .join("."),
        HirSpaceExprKind::Paren(inner) => format!("({})", space_expr_shape(interner, inner)),
        HirSpaceExprKind::Mapping { domain, codomain } => format!(
            "({} → {})",
            space_expr_shape(interner, domain),
            space_expr_shape(interner, codomain)
        ),
        HirSpaceExprKind::Relation { left, right } => format!(
            "({} ↔ {})",
            space_expr_shape(interner, left),
            space_expr_shape(interner, right)
        ),
        HirSpaceExprKind::Specialize { base, .. } => {
            format!("{}<..>", space_expr_shape(interner, base))
        }
        HirSpaceExprKind::Apply { base, .. } => format!("{}(..)", space_expr_shape(interner, base)),
        HirSpaceExprKind::Binder {
            op,
            binder,
            domain,
            body,
            ..
        } => {
            let sym = match op {
                radix_syntax::SpaceBinderOp::Sum => "∑",
                radix_syntax::SpaceBinderOp::Product => "∏",
            };
            format!(
                "({sym} {} ∈ {} {{ {} }})",
                interner.resolve(*binder),
                space_expr_shape(interner, domain),
                space_expr_shape(interner, body)
            )
        }
        HirSpaceExprKind::Refine { base, constraints } => {
            let polarities: Vec<&str> = constraints
                .iter()
                .map(|c| match c.polarity {
                    SpaceConstraintPolarity::With => "with",
                    SpaceConstraintPolarity::Without => "without",
                })
                .collect();
            format!(
                "{}{{{}}}",
                space_expr_shape(interner, base),
                polarities.join(",")
            )
        }
        HirSpaceExprKind::Binary { left, op, right } => {
            let op_s = match op {
                SpaceBinOp::Product => "×",
                SpaceBinOp::Intersection => "∩",
                SpaceBinOp::Union => "∪",
                SpaceBinOp::Difference => "∖",
            };
            format!(
                "[{} {op_s} {}]",
                space_expr_shape(interner, left),
                space_expr_shape(interner, right)
            )
        }
    }
}

#[test]
fn relation_type_diagnostic_spelling_groups_mixed_operators() {
    let mut types = TypeTable::new();
    let a = SpaceRef::Named(DefId(USER_DEF_ID_BASE));
    let b = SpaceRef::Named(DefId(USER_DEF_ID_BASE + 1));
    let relation = SpaceRef::Relation {
        left: Box::new(a.clone()),
        right: Box::new(b.clone()),
    };
    for space in [
        SpaceRef::Mapping {
            domain: Box::new(a.clone()),
            codomain: Box::new(relation.clone()),
        },
        SpaceRef::Binary {
            left: Box::new(relation),
            op: SpaceBinOp::Product,
            right: Box::new(b),
        },
    ] {
        let ty = types.point(space);
        let spelling = radix_semantic::format_faber_type(ty, &types, &Interner::default(), &|id| {
            if id.0 == USER_DEF_ID_BASE {
                "A".into()
            } else {
                "B".into()
            }
        });
        let pack = load_pack("la");
        let result = radix_parser::parse(lex_with_locale_pack(
            &format!("functio f({spelling} p) {{}}\n"),
            &pack,
        ));
        assert!(result.success(), "{spelling}: {:?}", result.errors);
    }
}

#[test]
fn relation_refined_endpoint_preserves_predicate() {
    use radix_semantic::file_interface::{InterfaceSpaceRef, snapshot_space_ref};
    let fixture = radix_semantic::test_support::analyze_ok_la(
        "spatium A { axis magnitudo x ∈ [0, 1] }\nspatium B {}\nspatium R = A { cum x ≡ 1 } ↔ B\n",
    );
    let item = fixture.result.hir.as_ref().unwrap().items.iter().find(|item| {
        matches!(&item.kind, HirItemKind::Space(space) if fixture.interner.resolve(space.name) == "R")
    }).unwrap();
    let types = &fixture.result.types;
    let reference = types.space_relation(item.def_id).unwrap();
    let SpaceRef::Relation { left, .. } = reference else {
        panic!("relation");
    };
    let SpaceRef::Refine { span, .. } = left.as_ref() else {
        panic!("refinement");
    };
    assert!(types.space_refinement(*span).is_some());
    let mut restored = TypeTable::from_snapshot(types.snapshot()).unwrap();
    radix_semantic::reconstruct_space_domains_from_hir(
        fixture.result.hir.as_ref().unwrap(),
        &mut restored,
        &fixture.result.resolver,
    );
    let Some(SpaceRef::Relation { left, .. }) = restored.space_relation(item.def_id) else {
        panic!("restored relation");
    };
    let SpaceRef::Refine { span, .. } = left.as_ref() else {
        panic!("restored refinement");
    };
    assert!(restored.space_refinement(*span).is_some());
    let snapshot = snapshot_space_ref(
        reference,
        types,
        &fixture.interner,
        Some(&fixture.result.resolver),
        None,
    )
    .unwrap();
    assert!(
        matches!(snapshot, InterfaceSpaceRef::Relation { left, .. } if matches!(*left, InterfaceSpaceRef::Refine { predicate: Some(_), .. }))
    );
}

#[test]
fn relation_refined_point_annotation_roundtrips() {
    let source =
        "space A { axis size x ∈ [0, 1] }\nspace B {}\nfn f(point<A { with x ≡ 1 } ↔ B> p) {}\n";
    let (once, _, _) = analyze_and_emit(source, "en", "en", FormatStyle::Common);
    let (twice, _, _) = analyze_and_emit(&once, "en", "en", FormatStyle::Common);
    assert_eq!(once, twice);
    let pack = load_pack("en");
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    let function = analysis
        .hir
        .as_ref()
        .unwrap()
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) => Some(f),
            _ => None,
        })
        .unwrap();
    let radix_types::Type::Point(space @ SpaceRef::Relation { left, .. }) =
        analysis.types.get(function.params[0].ty)
    else {
        panic!("point relation");
    };
    let SpaceRef::Refine { span, .. } = left.as_ref() else {
        panic!("refined endpoint");
    };
    assert!(
        analysis.types.space_refinement(*span).is_some(),
        "ty {:?}, forms {:?}, diagnostics {:?}",
        function.params[0].ty,
        analysis.presentation.authored_types,
        analysis.diagnostics
    );
    let snapshot = radix_semantic::file_interface::snapshot_space_ref(
        space,
        &analysis.types,
        &parsed.interner,
        Some(&analysis.resolver),
        None,
    )
    .unwrap();
    assert!(
        matches!(snapshot, radix_semantic::file_interface::InterfaceSpaceRef::Relation { left, .. } if matches!(*left, radix_semantic::file_interface::InterfaceSpaceRef::Refine { predicate: Some(_), .. }))
    );
    let restored = TypeTable::from_snapshot(analysis.types.snapshot()).unwrap();
    assert!(matches!(
        radix_semantic::file_interface::snapshot_space_ref(
            space,
            &restored,
            &parsed.interner,
            Some(&analysis.resolver),
            None
        ),
        Err(radix_semantic::file_interface::FileInterfaceError::SpaceRefinementInvalid)
    ));
    let invalid = source.replace("x ≡ 1", "x ≡ true");
    let pack = load_pack("en");
    let mut parsed = radix_parser::parse(lex_with_locale_pack(&invalid, &pack));
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let invalid = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(!invalid.success());
}

#[test]
fn space_relation_export_import_refuses_live_use() {
    use radix_semantic::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceSpaceExport,
        snapshot_space_domain_with_identity, snapshot_space_ref,
    };
    use radix_semantic::passes::visibility_annotation::VisibilityTier;
    use radix_semantic::test_support::{analyze_ok_la, analyze_source_with_import_contract_la};
    use std::collections::BTreeMap;

    let producer = analyze_ok_la("spatium A {}\nspatium B {}\nspatium R = A ↔ B\n");
    let mut iface = FileInterface::new();
    for item in &producer.result.hir.as_ref().unwrap().items {
        let HirItemKind::Space(space) = &item.kind else {
            continue;
        };
        let name = producer.interner.resolve(space.name).to_owned();
        let types = &producer.result.types;
        let resolver = &producer.result.resolver;
        let domain = types.space_domain(item.def_id).map(|value| {
            snapshot_space_domain_with_identity(value, types, &producer.interner, resolver, None)
                .unwrap()
        });
        let relation = types.space_relation(item.def_id).map(|value| {
            snapshot_space_ref(value, types, &producer.interner, Some(resolver), None).unwrap()
        });
        iface.insert(FileExport {
            name: name.clone(),
            kind: FileExportKind::Space(InterfaceSpaceExport {
                name,
                params: vec![],
                witness_kinds: vec![],
                value_params: vec![],
                axes: vec![],
                methods: vec![],
                is_derived: space.derived.is_some(),
                domain,
                mapping: None,
                relation,
                family: None,
                binder: None,
            }),
        });
    }
    let exports = ["A", "B", "R"]
        .into_iter()
        .map(|name| (name.to_owned(), VisibilityTier::Public))
        .collect();
    let fixture = analyze_source_with_import_contract_la(
        "importa ex \"./rel\" g\nfunctio f(punctum<g.R> p) {}\n",
        BTreeMap::from([("g".to_owned(), exports)]),
        BTreeMap::from([("g".to_owned(), iface.clone())]),
    );
    assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
    let exports = ["A", "B", "R"]
        .into_iter()
        .map(|name| (name.to_owned(), VisibilityTier::Public))
        .collect();
    let used = analyze_source_with_import_contract_la(
        "importa ex \"./rel\" g\nfunctio f() → signatus { redde g.R.rank() }\n",
        BTreeMap::from([("g".to_owned(), exports)]),
        BTreeMap::from([("g".to_owned(), iface)]),
    );
    assert!(
        used.result.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::SpaceRelationNotImplemented)),
        "{:?}",
        used.result.diagnostics
    );
}

#[test]
fn space_relation_live_use_is_refused() {
    let pack = load_pack("en");
    for source in [
        "space A {}\nspace R = A ↔ A\nfn f() → signed { return R.rank() }\n",
        "space A {}\nfn f(point<A ↔ A> p) → list<signed> { return p.indices() }\n",
    ] {
        let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
        assert!(parsed.success(), "{:?}", parsed.errors);
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(pack.clone());
        let analysis = radix_semantic::analyze(
            &parsed.program.take().unwrap(),
            &config,
            &mut parsed.interner,
        );
        assert!(
            analysis.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::SpaceRelationNotImplemented)),
            "{:?}",
            analysis.diagnostics
        );
    }
}

#[test]
fn space_relation_analyzed_roundtrip_en_la() {
    for (locale, source) in [
        (
            "en",
            "space A {}\nspace B {}\nspace R = A ↔ B\nspace S = (A → B) ↔ A\nfn f(point<A ↔ B> p) {}\n",
        ),
        (
            "la",
            "spatium A {}\nspatium B {}\nspatium R = A ↔ B\nspatium S = (A → B) ↔ A\nfunctio f(punctum<A ↔ B> p) {}\n",
        ),
    ] {
        let (once, _, _) = analyze_and_emit(source, locale, locale, FormatStyle::Common);
        let (twice, _, _) = analyze_and_emit(&once, locale, locale, FormatStyle::Common);
        assert_eq!(once, twice);
        assert!(once.contains("A ↔ B"), "{once}");
        assert!(once.contains("(A → B) ↔ A"), "{once}");
    }
}

#[test]
fn space_relation_hir_format_and_reparse_en_la() {
    let mut interner = Interner::default();
    let a = HirSpaceExpr {
        id: HirId(0),
        span: Span::default(),
        kind: HirSpaceExprKind::Named {
            def_id: None,
            path: vec![interner.intern("A")],
        },
    };
    let b = HirSpaceExpr {
        id: HirId(0),
        span: Span::default(),
        kind: HirSpaceExprKind::Named {
            def_id: None,
            path: vec![interner.intern("B")],
        },
    };
    let relation = HirSpaceExpr {
        id: HirId(0),
        span: Span::default(),
        kind: HirSpaceExprKind::Relation {
            left: Box::new(a.clone()),
            right: Box::new(b.clone()),
        },
    };
    let mapping = HirSpaceExpr {
        id: HirId(0),
        span: Span::default(),
        kind: HirSpaceExprKind::Mapping {
            domain: Box::new(a),
            codomain: Box::new(relation.clone()),
        },
    };
    let types = TypeTable::new();
    let codegen = FaberCodegen::new(&types, &interner);
    for locale in ["en", "la"] {
        let pack = load_pack(locale);
        let surface = Surface(PackSurface::locale(&pack));
        for (expr, expected) in [(&relation, "A ↔ B"), (&mapping, "A → (A ↔ B)")] {
            let mut writer = radix_codegen_shared::CodeWriter::new();
            codegen.write_space_expr(expr, &Default::default(), &surface, &mut writer);
            let emitted = writer.finish();
            assert_eq!(emitted, expected);
            let keyword = if locale == "en" { "space" } else { "spatium" };
            let parsed = radix_parser::parse(lex_with_locale_pack(
                &format!("{keyword} S = {emitted}\n"),
                &pack,
            ));
            assert!(parsed.success(), "{:?}", parsed.errors);
        }
    }
}

#[test]
fn space_mapping_hir_format_and_reparse_en_la() {
    fn named(interner: &mut Interner, name: &str) -> HirSpaceExpr {
        HirSpaceExpr {
            id: HirId(0),
            span: Span::default(),
            kind: HirSpaceExprKind::Named {
                def_id: None,
                path: vec![interner.intern(name)],
            },
        }
    }
    fn mapping(domain: HirSpaceExpr, codomain: HirSpaceExpr) -> HirSpaceExpr {
        HirSpaceExpr {
            id: HirId(0),
            span: Span::default(),
            kind: HirSpaceExprKind::Mapping {
                domain: Box::new(domain),
                codomain: Box::new(codomain),
            },
        }
    }
    let mut interner = Interner::default();
    let a = named(&mut interner, "A");
    let b = named(&mut interner, "B");
    let c = named(&mut interner, "C");
    let cases = [
        (
            mapping(a.clone(), mapping(b.clone(), c.clone())),
            "A → B → C",
        ),
        (
            mapping(mapping(a.clone(), b.clone()), c.clone()),
            "(A → B) → C",
        ),
        (
            mapping(
                HirSpaceExpr {
                    id: HirId(0),
                    span: Span::default(),
                    kind: HirSpaceExprKind::Binary {
                        left: Box::new(a),
                        op: SpaceBinOp::Product,
                        right: Box::new(b),
                    },
                },
                c,
            ),
            "A × B → C",
        ),
    ];
    let types = TypeTable::new();
    let codegen = FaberCodegen::new(&types, &interner);
    for locale in ["en", "la"] {
        let pack = load_pack(locale);
        let surface = Surface(PackSurface::locale(&pack));
        for (expr, expected) in &cases {
            let mut writer = radix_codegen_shared::CodeWriter::new();
            codegen.write_space_expr(expr, &Default::default(), &surface, &mut writer);
            let emitted = writer.finish();
            assert_eq!(&emitted, expected);
            let keyword = if locale == "en" { "space" } else { "spatium" };
            let parsed = radix_parser::parse(lex_with_locale_pack(
                &format!("{keyword} S = {emitted}\n"),
                &pack,
            ));
            assert!(parsed.success(), "{:?}", parsed.errors);
            let radix_syntax::StmtKind::Space(space) = &parsed.program.unwrap().statements[0].kind
            else {
                panic!("space")
            };
            assert!(matches!(
                space.derived.as_ref().unwrap().kind,
                radix_syntax::SpaceExprKind::Mapping { .. }
            ));
        }
    }
}

fn space_ref_shape(
    names: &handroll::FxHashMap<DefId, radix_lexer::Symbol>,
    interner: &Interner,
    space: &SpaceRef,
) -> String {
    match space {
        SpaceRef::Named(def_id) => names
            .get(def_id)
            .map_or("?".to_owned(), |sym| interner.resolve(*sym).to_owned()),
        SpaceRef::Specialize { base, .. } => {
            format!("{}<..>", space_ref_shape(names, interner, base))
        }
        SpaceRef::Apply { base, .. } => format!("{}(..)", space_ref_shape(names, interner, base)),
        SpaceRef::Binder {
            op, domain, body, ..
        } => {
            let sym = match op {
                radix_syntax::SpaceBinderOp::Sum => "∑",
                radix_syntax::SpaceBinderOp::Product => "∏",
            };
            format!(
                "({sym} _ ∈ {} {{ {} }})",
                space_ref_shape(names, interner, domain),
                space_ref_shape(names, interner, body)
            )
        }
        SpaceRef::Refine { base, .. } => {
            format!("{}{{..}}", space_ref_shape(names, interner, base))
        }
        SpaceRef::Mapping { domain, codomain } => format!(
            "[{} → {}]",
            space_ref_shape(names, interner, domain),
            space_ref_shape(names, interner, codomain)
        ),
        SpaceRef::Relation { left, right } => format!(
            "[{} ↔ {}]",
            space_ref_shape(names, interner, left),
            space_ref_shape(names, interner, right)
        ),
        SpaceRef::Binary { left, op, right } => {
            let op_s = match op {
                SpaceBinOp::Product => "×",
                SpaceBinOp::Intersection => "∩",
                SpaceBinOp::Union => "∪",
                SpaceBinOp::Difference => "∖",
            };
            format!(
                "[{} {op_s} {}]",
                space_ref_shape(names, interner, left),
                space_ref_shape(names, interner, right)
            )
        }
    }
}

fn collect_def_names(
    hir: &radix_hir::HirModule,
) -> handroll::FxHashMap<DefId, radix_lexer::Symbol> {
    let mut map = handroll::FxHashMap::default();
    for item in &hir.items {
        if let HirItemKind::Space(space) = &item.kind {
            map.insert(item.def_id, space.name);
        }
    }
    map
}

#[test]
fn space_relations_roundtrip_across_core_locales() {
    let source = r#"
space Grid { axis size x ∈ [1, 2, 3] }
space Small = Grid { with x ≼ 2 }
fn check(point<Grid> p) → bool {
    return (p ∈ Small) and (p ∉ Small) and (Small ⊂ Grid) and (Small ⊆ Grid)
        and (Grid ⊃ Small) and (Grid ⊇ Small) and (Small ≢ Grid)
}
"#;
    let (canonical, _, _) = analyze_and_emit(source, "en", "en", FormatStyle::Preserve);
    let (latin, _, _) = analyze_and_emit(source, "en", "la", FormatStyle::Preserve);
    for glyph in ["∈", "∉", "⊂", "⊆", "⊃", "⊇", "≢"] {
        assert!(latin.contains(glyph), "missing {glyph}: {latin}");
    }
    let (roundtrip, _, _) = analyze_and_emit(&latin, "la", "en", FormatStyle::Preserve);
    assert_eq!(roundtrip, canonical);
}

#[test]
fn space_formatting_is_idempotent_and_preserves_grouping_polarity_and_therefore() {
    let source = "\
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]

    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3

    fn samples() → size ∴ edge * edge * channels
}

space A {
    axis size x ∈ [1, 2]
}

space B = A { with x ≡ 0 }

space C {
    axis size z ∈ [5, 6]
}
space D = A { with x ≡ 2 }

space Small = Patch<size 8> {
    with edge ≼ 4
    without channels ≡ 3
}

space SingleRefine = Patch<size 8> { with edge ≼ 4 }

space Grouped = (A ∪ B) × C

space Ungrouped = A × C ∪ B × C

space LeftDiff = A ∖ B ∖ D

space RightDiff = A ∖ (B ∖ D)

space RefineProduct = (A × C) { with x ≡ 1 }

space ProductWithRefine = A × C { with z ≡ 5 }

fn build(point<Patch<size 8>> p, point<(A ∪ B) × C> q, point<A × C ∪ B × C> r) → point<A ∖ (B ∖ D)> {
    let point<Patch<size 8>> updated ← point<Patch<size 8>> { edge ← 4 } from p
    let point<Small> refined ← point<Small> { edge ← 4, channels ← 1 }
    let point<A ∖ B> empty ← point<A ∖ B> { x ← 1 }
    return point<A ∖ (B ∖ D)> { x ← 1 }
}
";

    for style in [
        FormatStyle::Preserve,
        FormatStyle::Common,
        FormatStyle::Canonical,
        FormatStyle::Compact,
    ] {
        let (first, hir1, interner1) = analyze_and_emit(source, "en", "en", style);
        let (second, hir2, interner2) = analyze_and_emit(&first, "en", "en", style);
        assert_eq!(
            first, second,
            "formatting must be idempotent under {style:?}\n--- first ---\n{first}\n--- second ---\n{second}"
        );

        assert!(
            first.contains("∴"),
            "must retain ∴ under {style:?}:\n{first}"
        );
        assert!(
            first.contains("with Side % edge ≡ 0"),
            "must retain `with` under {style:?}:\n{first}"
        );
        assert!(
            first.contains("without edge ≡ 4 and channels ≡ 3"),
            "must retain `without` under {style:?}:\n{first}"
        );
        assert!(
            first.contains(
                "space Small = Patch<size 8> {\n    with edge ≼ 4\n    without channels ≡ 3\n}"
            ),
            "must retain multiline derived refinement:\n{first}"
        );
        assert!(
            first.contains("space SingleRefine = Patch<size 8> { with edge ≼ 4 }"),
            "must retain single-line derived refinement:\n{first}"
        );
        assert!(
            first.contains("space Grouped = (A ∪ B) × C"),
            "must retain `(A ∪ B) × C` grouping:\n{first}"
        );
        assert!(
            first.contains("space Ungrouped = A × C ∪ B × C"),
            "must retain `A × C ∪ B × C` grouping:\n{first}"
        );
        assert!(
            first.contains("space LeftDiff = A ∖ B ∖ D"),
            "must retain `A ∖ B ∖ D`:\n{first}"
        );
        assert!(
            first.contains("space RightDiff = A ∖ (B ∖ D)"),
            "must retain `A ∖ (B ∖ D)`:\n{first}"
        );
        assert!(
            first.contains("space RefineProduct = (A × C) { with x ≡ 1 }"),
            "must retain `(A × C) {{ with x ≡ 1 }}`:\n{first}"
        );
        assert!(
            first.contains("space ProductWithRefine = A × C { with z ≡ 5 }"),
            "must retain `A × B {{ with y ≡ 3 }}`:\n{first}"
        );
        assert!(
            first.contains("point<(A ∪ B) × C>"),
            "must retain grouping in point<(A ∪ B) × C>:\n{first}"
        );
        assert!(
            first.contains("point<A × C ∪ B × C>"),
            "must retain precedence in point<A × C ∪ B × C>:\n{first}"
        );
        assert!(
            first.contains("point<A ∖ (B ∖ D)>"),
            "must retain right-assoc grouping in point<A ∖ (B ∖ D)>:\n{first}"
        );
        assert!(
            first.contains("point<Patch<size 8>> { edge ← 4 } from p"),
            "must retain PointConstruct with from spread:\n{first}"
        );
        assert!(
            first.contains("point<Small> { edge ← 4, channels ← 1 }"),
            "must retain PointConstruct on derived refinement:\n{first}"
        );

        let find_derived = |hir: &radix_hir::HirModule, interner: &Interner, name: &str| {
            hir.items
                .iter()
                .find_map(|item| match &item.kind {
                    HirItemKind::Space(s) if interner.resolve(s.name) == name => {
                        s.derived.as_ref().map(|d| space_expr_shape(interner, d))
                    }
                    _ => None,
                })
                .expect("derived space")
        };

        assert_eq!(
            find_derived(&hir1, &interner1, "Grouped"),
            "[([A ∪ B]) × C]"
        );
        assert_eq!(
            find_derived(&hir2, &interner2, "Grouped"),
            "[([A ∪ B]) × C]"
        );
        assert_eq!(
            find_derived(&hir1, &interner1, "Ungrouped"),
            "[[A × C] ∪ [B × C]]"
        );
        assert_eq!(
            find_derived(&hir2, &interner2, "Ungrouped"),
            "[[A × C] ∪ [B × C]]"
        );
        assert_eq!(find_derived(&hir1, &interner1, "LeftDiff"), "[[A ∖ B] ∖ D]");
        assert_eq!(find_derived(&hir2, &interner2, "LeftDiff"), "[[A ∖ B] ∖ D]");
        assert_eq!(
            find_derived(&hir1, &interner1, "RightDiff"),
            "[A ∖ ([B ∖ D])]"
        );
        assert_eq!(
            find_derived(&hir2, &interner2, "RightDiff"),
            "[A ∖ ([B ∖ D])]"
        );
        assert_eq!(
            find_derived(&hir1, &interner1, "RefineProduct"),
            "([A × C]){with}"
        );
        assert_eq!(
            find_derived(&hir1, &interner1, "ProductWithRefine"),
            "[A × C{with}]"
        );
    }
}

#[test]
fn space_en_la_en_roundtrip_recovers_equivalent_declarations() {
    let source_en = "\
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]

    with Side % edge ≡ 0
    without edge ≡ 4 and channels ≡ 3

    fn samples() → size ∴ edge * edge * channels
}

space A {
    axis size x ∈ [1, 2]
}

space B = A { with x ≡ 0 }

space C {
    axis size z ∈ [5, 6]
}

space Small = Patch<size 8> {
    with edge ≼ 4
    without channels ≡ 3
}

space Grouped = (A ∪ B) × C

space Ungrouped = A × C ∪ B × C

space MultilineDiff = A
    ∖ B
    ∖ B

fn use_points(point<Patch<size 8>> p, list<point<Patch<size 16>>> ps) → point<(A ∪ B) × C> {
    let point<Patch<size 8>> next ← point<Patch<size 8>> { edge ← 4 } from p
    let point<Small> refined ← point<Small> { edge ← 4, channels ← 1 }
    let point<A ∖ B> empty ← point<A ∖ B> { x ← 1 }
    return point<(A ∪ B) × C> { x ← 1, z ← 5 }
}
";

    let (en_canonical, _, _) = analyze_and_emit(source_en, "en", "en", FormatStyle::Preserve);
    let (la_code, _, _) = analyze_and_emit(source_en, "en", "la", FormatStyle::Preserve);

    assert!(
        la_code.contains("spatium Patch<magnitudo Side>"),
        "{la_code}"
    );
    assert!(
        la_code.contains("axis insignatus edge ∈ [2, 4, 8]"),
        "{la_code}"
    );
    assert!(la_code.contains("cum Side % edge ≡ 0"), "{la_code}");
    assert!(
        la_code.contains("sine edge ≡ 4 et channels ≡ 3"),
        "{la_code}"
    );
    assert!(
        la_code.contains("functio samples() → insignatus ∴ edge * edge * channels"),
        "{la_code}"
    );
    assert!(
        la_code.contains(
            "spatium Small = Patch<magnitudo 8> {\n    cum edge ≼ 4\n    sine channels ≡ 3\n}"
        ),
        "{la_code}"
    );
    assert!(
        la_code.contains("spatium Grouped = (A ∪ B) × C"),
        "{la_code}"
    );
    assert!(
        la_code.contains("spatium Ungrouped = A × C ∪ B × C"),
        "{la_code}"
    );
    assert!(
        la_code.contains("spatium MultilineDiff = A ∖ B ∖ B"),
        "{la_code}"
    );
    assert!(
        la_code.contains("lista<punctum<Patch<magnitudo 16>>> ps"),
        "{la_code}"
    );
    assert!(
        la_code.contains("punctum<Patch<magnitudo 8>> { edge ← 4 } ex p"),
        "{la_code}"
    );
    assert!(
        la_code.contains("punctum<Small> { edge ← 4, channels ← 1 }"),
        "{la_code}"
    );

    let (en_roundtrip, hir_rt, interner_rt) =
        analyze_and_emit(&la_code, "la", "en", FormatStyle::Preserve);
    assert_eq!(
        en_roundtrip, en_canonical,
        "en → la → en must match en → en\n--- en_canonical ---\n{en_canonical}\n--- en_roundtrip ---\n{en_roundtrip}"
    );

    // Verify structural preservation on the reparsed & re-analyzed HIR.
    let patch = hir_rt
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(s) if interner_rt.resolve(s.name) == "Patch" => Some(s),
            _ => None,
        })
        .expect("Patch space");
    assert_eq!(patch.type_params.len(), 1);
    assert_eq!(patch.type_params[0].kind, GenericParamKind::Size);
    assert_eq!(interner_rt.resolve(patch.type_params[0].name), "Side");
    assert_eq!(
        patch
            .axes
            .iter()
            .map(|a| interner_rt.resolve(a.name))
            .collect::<Vec<_>>(),
        vec!["edge", "channels"]
    );
    assert_eq!(patch.constraints.len(), 2);
    assert_eq!(patch.constraints[0].polarity, SpaceConstraintPolarity::With);
    assert_eq!(
        patch.constraints[1].polarity,
        SpaceConstraintPolarity::Without
    );
    assert_eq!(patch.methods.len(), 1);
    assert_eq!(interner_rt.resolve(patch.methods[0].name), "samples");

    let small = hir_rt
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(s) if interner_rt.resolve(s.name) == "Small" => Some(s),
            _ => None,
        })
        .expect("Small space");
    assert_eq!(
        space_expr_shape(&interner_rt, small.derived.as_ref().unwrap()),
        "Patch<..>{with,without}"
    );

    let diff = hir_rt
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(s) if interner_rt.resolve(s.name) == "MultilineDiff" => Some(s),
            _ => None,
        })
        .expect("MultilineDiff space");
    assert_eq!(
        space_expr_shape(&interner_rt, diff.derived.as_ref().unwrap()),
        "[[A ∖ B] ∖ B]"
    );

    // Check Type::Point and PointConstruct in `use_points`.
    let en_pack = load_pack("en");
    let mut parsed = radix_parser::parse(lex_with_locale_pack(&en_roundtrip, &en_pack));
    assert!(parsed.success());
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(en_pack);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success());
    let rt_hir = analysis.hir.as_ref().unwrap();
    let rt_names = collect_def_names(rt_hir);
    let rt_fn = rt_hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if parsed.interner.resolve(f.name) == "use_points" => Some(f),
            _ => None,
        })
        .unwrap();
    let radix_types::Type::Point(ret_space) = analysis.types.get(rt_fn.ret_ty.unwrap()) else {
        panic!("expected Type::Point");
    };
    assert_eq!(
        space_ref_shape(&rt_names, &parsed.interner, ret_space),
        "[[A ∪ B] × C]"
    );

    let body_stmts = &rt_fn.body.as_ref().unwrap().statements;
    assert_eq!(body_stmts.len(), 4);
    assert!(matches!(
        &body_stmts[0].kind,
        radix_hir::HirStatementKind::Local(l)
            if matches!(
                l.init.as_ref().map(|e| &e.kind),
                Some(HirExpressionKind::PointConstruct { fields, .. })
                    if fields.iter().any(|f| matches!(f.key, HirObjectKey::Spread(_)))
            )
    ));
}

#[test]
fn point_construct_preserves_inline_refinement_and_spread_member_parens() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let span = Span::new(0, 0);

    let patch_sym = interner.intern("Patch");
    let edge_sym = interner.intern("edge");
    let p_sym = interner.intern("p");
    let f_sym = interner.intern("f");
    let patch_def = DefId(USER_DEF_ID_BASE + 1);
    let edge_def = DefId(USER_DEF_ID_BASE + 2);
    let p_def = DefId(USER_DEF_ID_BASE + 3);
    let fn_def = DefId(USER_DEF_ID_BASE + 4);

    let size_8 = types.intern_index(IndexExpr::Literal(8));
    let unsigned_ty = types.primitive(Primitive::Unsigned);
    let point_ty = types.point(SpaceRef::Specialize {
        base: Box::new(SpaceRef::Named(patch_def)),
        args: vec![AppliedArg::Size(size_8)],
    });

    let space_expr = HirSpaceExpr {
        id: HirId(1),
        kind: HirSpaceExprKind::Refine {
            base: Box::new(HirSpaceExpr {
                id: HirId(2),
                kind: HirSpaceExprKind::Specialize {
                    base: Box::new(HirSpaceExpr {
                        id: HirId(3),
                        kind: HirSpaceExprKind::Named {
                            def_id: Some(patch_def),
                            path: vec![patch_sym],
                        },
                        span,
                    }),
                    args: vec![AppliedArg::Size(size_8)],
                },
                span,
            }),
            constraints: vec![HirSpaceConstraint {
                polarity: SpaceConstraintPolarity::With,
                annotations: Vec::new(),
                predicate: HirExpression {
                    id: HirId(4),
                    kind: HirExpressionKind::Binary(
                        radix_hir::HirBinOp::LtEq,
                        Box::new(HirExpression {
                            id: HirId(5),
                            kind: HirExpressionKind::Path(edge_def),
                            ty: Some(unsigned_ty),
                            span,
                        }),
                        Box::new(HirExpression {
                            id: HirId(6),
                            kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(4)),
                            ty: Some(unsigned_ty),
                            span,
                        }),
                    ),
                    ty: Some(types.primitive(Primitive::Bool)),
                    span,
                },
                span,
            }],
        },
        span,
    };

    let construct_with_spread = HirExpression {
        id: HirId(7),
        kind: HirExpressionKind::PointConstruct {
            space: space_expr,
            target: point_ty,
            fields: vec![
                HirObjectField {
                    key: HirObjectKey::Ident(edge_sym),
                    value: Some(HirExpression {
                        id: HirId(8),
                        kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(4)),
                        ty: Some(unsigned_ty),
                        span,
                    }),
                },
                HirObjectField {
                    key: HirObjectKey::Spread(HirExpression {
                        id: HirId(9),
                        kind: HirExpressionKind::Path(p_def),
                        ty: Some(point_ty),
                        span,
                    }),
                    value: None,
                },
            ],
        },
        ty: Some(point_ty),
        span,
    };

    let member_expr = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Field(Box::new(construct_with_spread), edge_sym),
        ty: Some(unsigned_ty),
        span,
    };

    let module = radix_hir::HirModule {
        items: vec![
            HirItem {
                annotations: Vec::new(),
                id: HirId(11),
                def_id: patch_def,
                kind: HirItemKind::Space(radix_hir::HirSpaceDecl {
                    name: patch_sym,
                    type_params: Vec::new(),
                    witness_kinds: Vec::new(),
                    value_params: Vec::new(),
                    derived: None,
                    axes: vec![radix_hir::HirSpaceAxis {
                        def_id: edge_def,
                        name: edge_sym,
                        ty: unsigned_ty,
                        domain: HirExpression {
                            id: HirId(12),
                            kind: HirExpressionKind::Array(Vec::new()),
                            ty: None,
                            span,
                        },
                        annotations: Vec::new(),
                        order: 0,
                        span,
                    }],
                    axis_lookup: [(edge_sym, edge_def)].into_iter().collect(),
                    constraints: Vec::new(),
                    methods: Vec::new(),
                    method_lookup: handroll::FxHashMap::default(),
                }),
                span,
            },
            HirItem {
                annotations: Vec::new(),
                id: HirId(13),
                def_id: fn_def,
                kind: HirItemKind::Function(Box::new(HirFunction {
                    name: f_sym,
                    type_params: Vec::new(),
                    params: vec![radix_hir::HirParam {
                        def_id: p_def,
                        name: p_sym,
                        ty: point_ty,
                        mode: radix_hir::HirParamMode::Owned,
                        optional: false,
                        sponte: false,
                        default: None,
                        span,
                    }],
                    cli_args: None,
                    ret_ty: Some(unsigned_ty),
                    err_ty: None,
                    body: Some(HirBlock {
                        statements: vec![radix_hir::HirStatement {
                            id: HirId(14),
                            kind: radix_hir::HirStatementKind::Return(Some(member_expr)),
                            span,
                        }],
                        expr: None,
                        span,
                        ..Default::default()
                    }),
                    posture: CallablePosture::SyncFinite,
                    is_async: false,
                    is_generator: false,
                    is_readonly: false,
                    is_capturing: false,
                    is_pure: false,
                    is_static: false,
                    is_arena: false,
                    is_kernel: false,
                    field_walk_instance: false,
                    field_walk_template: false,
                    test: None,
                })),
                span,
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_is_async: false,
        entry_args_name: None,
    };

    for (locale, expected) in [
        (
            "en",
            "return (point<Patch<size 8> { with edge ≼ 4 }> { edge ← 4 } from p).edge",
        ),
        (
            "la",
            "redde (punctum<Patch<magnitudo 8> { cum edge ≼ 4 }> { edge ← 4 } ex p).edge",
        ),
    ] {
        let pack = load_pack(locale);
        let surface = Surface(PackSurface::locale(&pack));
        let emitted = FaberCodegen::new(&types, &interner)
            .generate(&module, &crate::empty_presentation(), &surface)
            .expect("codegen")
            .code;
        assert!(emitted.contains(expected), "{locale}:\n{emitted}");
        let reparsed = radix_parser::parse(lex_with_locale_pack(&emitted, &pack));
        assert!(
            reparsed.success(),
            "{locale} reparse failed: {:?}\n{emitted}",
            reparsed.errors
        );
    }
}

#[test]
fn space_declarations_survive_wrapping() {
    let source = "\
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    with Side % edge ≡ 0
    fn samples() → size ∴ edge * edge
}

space Combined = (Patch<size 8> ∪ Patch<size 8>) { with edge ≼ 4 }

fn make_pt(point<Patch<size 8>> p) → point<Patch<size 8>> {
    return point<Patch<size 8>> { edge ← 4 } from p
}
";
    let (emitted, _, _) = analyze_and_emit(source, "en", "en", FormatStyle::Preserve);
    let en_pack = load_pack("en");
    let wrapped = wrap_faber_source(&emitted, 36, Some(&en_pack));
    let (reemitted, _, _) = analyze_and_emit(&wrapped, "en", "en", FormatStyle::Preserve);
    assert_eq!(reemitted, emitted, "wrapped output:\n{wrapped}");
}

#[test]
fn space_la_en_la_roundtrip_and_unparenthesized_hir_precedence() {
    let source_la = "\
spatium A {
    axis magnitudo x ∈ [1, 2]
}

spatium B = A { cum x ≡ 2 }
spatium C = A { cum x ≡ 0 }

spatium InterUnion = A ∩ (B ∪ C)

spatium UnionInter = (A ∪ B) ∩ C

spatium TrailDiff = A ∖
    B ∖
    C

functio pick(punctum<(A ∪ B) ∩ C> p, punctum<A ∩ (B ∪ C)> q) → punctum<A ∖ B ∖ C> {
    redde punctum<A ∖ B ∖ C> { x ← 1 }
}
";

    let (la_canonical, _, _) = analyze_and_emit(source_la, "la", "la", FormatStyle::Preserve);
    let (en_code, _, _) = analyze_and_emit(source_la, "la", "en", FormatStyle::Preserve);
    assert!(
        en_code.contains("space InterUnion = A ∩ (B ∪ C)"),
        "{en_code}"
    );
    assert!(
        en_code.contains("space UnionInter = (A ∪ B) ∩ C"),
        "{en_code}"
    );
    assert!(en_code.contains("space TrailDiff = A ∖ B ∖ C"), "{en_code}");
    assert!(
        en_code.contains("fn pick(point<(A ∪ B) ∩ C> p, point<A ∩ (B ∪ C)> q) → point<A ∖ B ∖ C>"),
        "{en_code}"
    );
    let (la_roundtrip, _, _) = analyze_and_emit(&en_code, "en", "la", FormatStyle::Preserve);
    assert_eq!(la_roundtrip, la_canonical);

    // Verify unparenthesized HIR `HirSpaceExprKind::Binary` under `Specialize` / `Binary`
    // emits necessary parens without `Paren` wrapper nodes.
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let span = Span::new(0, 0);
    let a_sym = interner.intern("A");
    let b_sym = interner.intern("B");
    let c_sym = interner.intern("C");
    let derived_sym = interner.intern("Derived");
    let a_def = DefId(USER_DEF_ID_BASE + 10);
    let b_def = DefId(USER_DEF_ID_BASE + 11);
    let c_def = DefId(USER_DEF_ID_BASE + 12);
    let derived_def = DefId(USER_DEF_ID_BASE + 13);
    let size_8 = types.intern_index(IndexExpr::Literal(8));

    let mk_named = |def_id, sym| HirSpaceExpr {
        id: HirId(1),
        kind: HirSpaceExprKind::Named {
            def_id: Some(def_id),
            path: vec![sym],
        },
        span,
    };
    let unparen_expr = HirSpaceExpr {
        id: HirId(2),
        kind: HirSpaceExprKind::Specialize {
            base: Box::new(HirSpaceExpr {
                id: HirId(3),
                kind: HirSpaceExprKind::Binary {
                    left: Box::new(HirSpaceExpr {
                        id: HirId(4),
                        kind: HirSpaceExprKind::Binary {
                            left: Box::new(mk_named(a_def, a_sym)),
                            op: SpaceBinOp::Union,
                            right: Box::new(mk_named(b_def, b_sym)),
                        },
                        span,
                    }),
                    op: SpaceBinOp::Product,
                    right: Box::new(mk_named(c_def, c_sym)),
                },
                span,
            }),
            args: vec![AppliedArg::Size(size_8)],
        },
        span,
    };

    let module = radix_hir::HirModule {
        items: vec![HirItem {
            annotations: Vec::new(),
            id: HirId(5),
            def_id: derived_def,
            kind: HirItemKind::Space(radix_hir::HirSpaceDecl {
                name: derived_sym,
                type_params: Vec::new(),
                witness_kinds: Vec::new(),
                value_params: Vec::new(),
                derived: Some(unparen_expr),
                axes: Vec::new(),
                axis_lookup: handroll::FxHashMap::default(),
                constraints: Vec::new(),
                methods: Vec::new(),
                method_lookup: handroll::FxHashMap::default(),
            }),
            span,
        }],
        entry: None,
        entry_annotations: Vec::new(),
        entry_is_async: false,
        entry_args_name: None,
    };

    let en_pack = load_pack("en");
    let surface = Surface(PackSurface::locale(&en_pack));
    let emitted = FaberCodegen::new(&types, &interner)
        .generate(&module, &crate::empty_presentation(), &surface)
        .expect("codegen")
        .code;
    assert_eq!(emitted, "space Derived = ((A ∪ B) × C)<size 8>\n");
}

#[test]
fn for_from_specialized_space_roundtrips_all_styles_and_locales() {
    let en_src = r#"
space Pixels<size H, size W> {
    axis size row ∈ 0 ‥ H
    axis size col ∈ 0 ‥ W
}

@ public
kernel fill<size N>(mut tensor<u32, [N, 3]> out) → void {
    for from Pixels<size N, size 3> at [i, j] thread lane let [row, col] {
        out[[i, j]] ← row
    }
}
"#;
    for style in [
        FormatStyle::Preserve,
        FormatStyle::Common,
        FormatStyle::Canonical,
        FormatStyle::Compact,
    ] {
        let (first, _, _) = analyze_and_emit(en_src, "en", "en", style);
        assert!(
            first.contains("Pixels<size N, size 3>"),
            "style {style:?} dropped specialization:\n{first}"
        );
        let (second, _, _) = analyze_and_emit(&first, "en", "en", style);
        assert_eq!(first, second, "style {style:?} not idempotent");
    }

    let (la_code, _, _) = analyze_and_emit(en_src, "en", "la", FormatStyle::Preserve);
    assert!(
        la_code.contains("Pixels<magnitudo N, magnitudo 3>"),
        "la emit dropped specialization:\n{la_code}"
    );
    let (en_back, _, _) = analyze_and_emit(&la_code, "la", "en", FormatStyle::Preserve);
    assert!(
        en_back.contains("Pixels<size N, size 3>"),
        "la→en roundtrip dropped specialization:\n{en_back}"
    );
}

#[test]
fn space_loop_binders_roundtrip_across_core_locales() {
    let source = r#"
space Grid {
    axis u32 edge ∈ [2, 4]
    axis bool enabled ∈ [true, false]
}
fn visit() → void {
    for from Grid at [i, j] let [edge, enabled] {
        let u32 e ← edge
        let bool b ← enabled
        let unsigned row ← i
        let unsigned col ← j
    }
}
"#;
    let (en, _, _) = analyze_and_emit(source, "en", "en", FormatStyle::Common);
    assert!(
        en.contains("for from Grid at [i, j] let [edge, enabled]"),
        "{en}"
    );
    let (la, _, _) = analyze_and_emit(&en, "en", "la", FormatStyle::Common);
    let (back, _, _) = analyze_and_emit(&la, "la", "en", FormatStyle::Common);
    assert!(
        back.contains("for from Grid at [i, j] let [edge, enabled]"),
        "{la}\n{back}"
    );
}

#[test]
fn analyzed_space_loop_is_refused_by_rust_source_target() {
    let source = "space Grid { axis u32 x ∈ [1, 2] }\nfn visit() → void { for from Grid let p { let u32 n ← p.x } }";
    let pack = load_pack("en");
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    let error = radix_codegen_shared::reject_space_loop(
        analysis.hir.as_ref().unwrap(),
        &analysis.types,
        radix_codegen_shared::unsupported::Target::HirRust,
    )
    .expect_err("Rust source emission must refuse space loops");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "space_loop_target_unsupported_not_yet")
    );
}

#[test]
fn unused_space_does_not_block_source_targets() {
    let source = "space Grid { axis u32 x ∈ [1, 2] }\nfn value() → u32 { return 7 }";
    let pack = load_pack("en");
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);
    assert!(
        radix_codegen_shared::reject_space_loop(
            analysis.hir.as_ref().unwrap(),
            &analysis.types,
            radix_codegen_shared::unsupported::Target::HirRust,
        )
        .is_ok()
    );
}

#[test]
fn space_map_coordinates_roundtrip_across_core_locales() {
    let source = r#"
space Grid { axis size x ∈ [2, 4] axis size y ∈ [1, 3] }
fn observe() → record<values: tensor<signed, [2, 2]>, valid: tensor<bool, [2, 2]>> {
    return map from Grid at [i, j] let p → signed { return p.x }
}
"#;
    let (en, _, _) = analyze_and_emit(source, "en", "en", FormatStyle::Common);
    assert!(en.contains("map from Grid at [i, j] let p"), "{en}");
    let (la, _, _) = analyze_and_emit(&en, "en", "la", FormatStyle::Common);
    let (back, _, _) = analyze_and_emit(&la, "la", "en", FormatStyle::Common);
    assert!(
        back.contains("map from Grid at [i, j] let p"),
        "{la}\n{back}"
    );
}

#[test]
fn point_type_annotation_preserves_inline_refinements_across_positions_and_locales() {
    let source = "\
space Patch<size Side> {
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
}

space A {
    axis size x ∈ [1, 2]
}

space B = A { with x ≡ 1 }

type SmallPoint = point<Patch<size 8> { without channels ≡ 3 }>

class Holder {
    let point<Patch<size 8> { with edge ≼ 4 }> field
}

interface Refiner {
    fn refine(
        point<Patch<size 8> { with edge ≼ 4 }> p,
        list<point<Patch<size 8> { without channels ≡ 3 }>> ps,
        point<(A ∪ B) { with x ≡ 1 }> grouped,
        point<Patch<size 8> {
            with edge ≼ 4
            without channels ≡ 3
        }> multi
    ) → point<A ∪ B { with x ≡ 1 }>
}

fn local_refinement() {
    let point<Patch<size 8> {
        with edge ≼ 4
        without channels ≡ 3
    }> ∪ none local ← null
}
";
    let (en, _, _) = analyze_and_emit(source, "en", "en", FormatStyle::Preserve);
    for expected in [
        "type SmallPoint = point<Patch<size 8> { without channels ≡ 3 }>",
        "point<Patch<size 8> { with edge ≼ 4 }> field",
        "point<Patch<size 8> { with edge ≼ 4 }> p",
        "list<point<Patch<size 8> { without channels ≡ 3 }>> ps",
        "point<(A ∪ B) { with x ≡ 1 }> grouped",
        "→ point<A ∪ B { with x ≡ 1 }>",
        "let point<Patch<size 8> {\n        with edge ≼ 4\n        without channels ≡ 3\n    }> ∪ none local ← null",
    ] {
        assert!(en.contains(expected), "missing `{expected}` in:\n{en}");
    }

    let (en_again, _, _) = analyze_and_emit(&en, "en", "en", FormatStyle::Preserve);
    assert_eq!(en_again, en, "EN round-trip must be idempotent");

    let (la, _, _) = analyze_and_emit(&en, "en", "la", FormatStyle::Preserve);
    for expected in [
        "typus SmallPoint = punctum<Patch<magnitudo 8> { sine channels ≡ 3 }>",
        "punctum<Patch<magnitudo 8> { cum edge ≼ 4 }> field",
        "punctum<Patch<magnitudo 8> { cum edge ≼ 4 }> p",
        "lista<punctum<Patch<magnitudo 8> { sine channels ≡ 3 }>> ps",
        "punctum<(A ∪ B) { cum x ≡ 1 }> grouped",
        "→ punctum<A ∪ B { cum x ≡ 1 }>",
        "sit punctum<Patch<magnitudo 8> {\n        cum edge ≼ 4\n        sine channels ≡ 3\n    }> ∪ nihil local ← nulla",
    ] {
        assert!(la.contains(expected), "missing `{expected}` in:\n{la}");
    }

    let (back, _, _) = analyze_and_emit(&la, "la", "en", FormatStyle::Preserve);
    assert_eq!(back, en, "en → la → en must match en → en");
}

#[test]
fn space_axis_implied_ranges_preserve_authored_spelling_and_roundtrip() {
    let source = "\
space Grid<size Width> {
    axis unsigned ex4 ∈ exclusive 4
    axis unsigned in3 ∈ inclusive 3
    axis unsigned ex0 ∈ exclusive 0
    axis unsigned in0 ∈ inclusive 0
    axis unsigned exw ∈ exclusive Width
    axis unsigned exs ∈ exclusive 8 step 2
    axis unsigned ins ∈ inclusive 8 step 2
    axis unsigned exp4 ∈ 0 ‥ 4
    axis unsigned exp3 ∈ 0 … 3
}
";
    let expected_en = [
        "axis unsigned ex4 ∈ exclusive 4",
        "axis unsigned in3 ∈ inclusive 3",
        "axis unsigned ex0 ∈ exclusive 0",
        "axis unsigned in0 ∈ inclusive 0",
        "axis unsigned exw ∈ exclusive Width",
        "axis unsigned exs ∈ exclusive 8 step 2",
        "axis unsigned ins ∈ inclusive 8 step 2",
        "axis unsigned exp4 ∈ 0 ‥ 4",
        "axis unsigned exp3 ∈ 0 … 3",
    ];
    let expected_la = [
        "axis insignatus ex4 ∈ ante 4",
        "axis insignatus in3 ∈ usque 3",
        "axis insignatus ex0 ∈ ante 0",
        "axis insignatus in0 ∈ usque 0",
        "axis insignatus exw ∈ ante Width",
        "axis insignatus exs ∈ ante 8 per 2",
        "axis insignatus ins ∈ usque 8 per 2",
        "axis insignatus exp4 ∈ 0 ‥ 4",
        "axis insignatus exp3 ∈ 0 … 3",
    ];
    for style in [
        FormatStyle::Preserve,
        FormatStyle::Common,
        FormatStyle::Canonical,
        FormatStyle::Compact,
    ] {
        let (en, _, _) = analyze_and_emit(source, "en", "en", style);
        for line in expected_en {
            assert!(en.contains(line), "{style:?} missing `{line}` in:\n{en}");
        }
        let (en_again, _, _) = analyze_and_emit(&en, "en", "en", style);
        assert_eq!(en_again, en, "{style:?} EN roundtrip must be idempotent");

        let (la, _, _) = analyze_and_emit(&en, "en", "la", style);
        for line in expected_la {
            assert!(la.contains(line), "{style:?} missing `{line}` in:\n{la}");
        }
        let (back, _, _) = analyze_and_emit(&la, "la", "en", style);
        assert_eq!(back, en, "{style:?} en → la → en must match en → en");
    }
}
#[test]
fn family_declaration_roundtrip_en_la() {
    let source = "\
space Team {\n    axis unsigned id ∈ exclusive 2\n}\n\
space Worker<space T, size N>(point<T> team) {\n    axis unsigned slot ∈ exclusive N\n}\n\
space Staff = Worker<Team, size 8>\n\
fn use(point<Team> team, point<Worker<Team, size 8>(team)> worker) → void {}\n";
    let (latin, _, _) = analyze_and_emit(source, "en", "la", FormatStyle::Common);
    assert!(
        latin.contains("spatium Worker<spatium T, magnitudo N>(punctum<T> team)"),
        "{latin}"
    );
    assert!(
        latin.contains("spatium Staff = Worker<Team, magnitudo 8>"),
        "{latin}"
    );
    assert!(
        latin.contains("punctum<Worker<Team, magnitudo 8>(team)> worker"),
        "{latin}"
    );
    let (english, _, _) = analyze_and_emit(&latin, "la", "en", FormatStyle::Common);
    assert!(
        english.contains("space Worker<space T, size N>(point<T> team)"),
        "{english}"
    );
}

#[test]
fn point_type_witness_roundtrip_en_la() {
    let source = "\
space Team { axis unsigned id ∈ exclusive 2 }\n\
space Worker<point P, size N>(P team) { axis unsigned slot ∈ exclusive N }\n\
space Staff = Worker<point<Team>, size 8>\n";
    let (latin, _, _) = analyze_and_emit(source, "en", "la", FormatStyle::Common);
    assert!(
        latin.contains("spatium Worker<punctum P, magnitudo N>(P team)"),
        "{latin}"
    );
    assert!(
        latin.contains("spatium Staff = Worker<punctum<Team>, magnitudo 8>"),
        "{latin}"
    );
    let (english, _, _) = analyze_and_emit(&latin, "la", "en", FormatStyle::Common);
    assert!(
        english.contains("space Worker<point P, size N>(P team)"),
        "{english}"
    );
    assert!(
        english.contains("space Staff = Worker<point<Team>, size 8>"),
        "{english}"
    );
}

#[test]
fn family_witness_does_not_make_space_a_value_type() {
    let source = "\
space Team { axis unsigned id ∈ exclusive 2 }\n\
fn use(Team team) → void {}\n";
    let pack = load_pack("en");
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(!analysis.success());
    assert!(format!("{:?}", analysis.diagnostics).contains("SpaceRequiresPointType"));
}

#[test]
fn family_alias_and_point_application_roundtrip_en_la() {
    let source = "\
space Team {\n    axis unsigned id ∈ exclusive 2\n}\n\
space Worker<size N>(point<Team> team) {\n    axis unsigned slot ∈ exclusive N\n}\n\
space Staff = Worker<size 8>\n\
fn use(point<Team> team, point<(Staff(team) × Team)> worker) → void {}\n";
    let (latin, _, _) = analyze_and_emit(source, "en", "la", FormatStyle::Common);
    assert!(
        latin.contains("spatium Staff = Worker<magnitudo 8>"),
        "{latin}"
    );
    assert!(
        latin.contains("punctum<(Staff(team) × Team)> worker"),
        "{latin}"
    );
    let (english, _, _) = analyze_and_emit(&latin, "la", "en", FormatStyle::Common);
    assert!(
        english.contains("point<(Staff(team) × Team)> worker"),
        "{english}"
    );
}

#[test]
fn partial_family_is_not_a_point_domain() {
    let source = "\
space Team { axis unsigned id ∈ exclusive 2 }\n\
space Worker<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }\n\
space Staff = Worker<size 8>\n\
fn use(point<Staff> worker) → void {}\n";
    let pack = load_pack("en");
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(
        !analysis.success(),
        "partial family was accepted as a point domain"
    );
    assert!(
        format!("{:?}", analysis.diagnostics).contains("SpaceFamilyPartial"),
        "{:?}",
        analysis.diagnostics
    );
}

#[test]
fn family_aliases_remain_partial_through_space_algebra() {
    for derived in [
        "Staff × Team",
        "Staff → Team",
        "Staff ↔ Team",
        "Staff { with true }",
    ] {
        let source = format!(
            "\
space Team {{ axis unsigned id ∈ exclusive 2 }}\n\
space Worker<size N>(point<Team> team) {{ axis unsigned slot ∈ exclusive N }}\n\
space Staff = Worker<size 8>\n\
space Mixed = {derived}\n\
fn use(point<Mixed> member) → void {{}}\n"
        );
        let pack = load_pack("en");
        let mut parsed = radix_parser::parse(lex_with_locale_pack(&source, &pack));
        assert!(parsed.success(), "{derived}: {:?}", parsed.errors);
        let mut config = radix_semantic::PassConfig::base();
        config.locale_pack = Some(pack);
        let analysis = radix_semantic::analyze(
            &parsed.program.take().unwrap(),
            &config,
            &mut parsed.interner,
        );
        assert!(
            !analysis.success(),
            "{derived} was accepted as a point domain"
        );
        assert!(
            format!("{:?}", analysis.diagnostics).contains("SpaceFamilyPartial"),
            "{derived}: {:?}",
            analysis.diagnostics
        );
    }
}

#[test]
fn partial_family_has_no_live_count() {
    let source = "\
space Team { axis unsigned id ∈ exclusive 2 }\n\
space Worker<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }\n\
space Staff = Worker<size 8>\n\
fn count() → unsigned { return Staff.length() }\n";
    let pack = load_pack("en");
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(
        !analysis.success(),
        "partial family was accepted as a countable domain"
    );
}

#[test]
fn applied_family_live_point_operation_is_refused() {
    let source = "\
space Team { axis unsigned id ∈ exclusive 2 }\n\
space Worker<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }\n\
space Staff = Worker<size 8>\n\
fn ordinal(point<Team> team, point<Staff(team)> worker) → unsigned { return worker.ordinal() }\n";
    let pack = load_pack("en");
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(
        !analysis.success(),
        "live family point operation was accepted"
    );
    assert!(
        format!("{:?}", analysis.diagnostics).contains("SpaceFamilyLiveUnsupported"),
        "{:?}",
        analysis.diagnostics
    );
}

#[test]
fn space_binders_roundtrip_both_locales_and_preserve_precedence() {
    let source = "\
space Team {
    axis unsigned id ∈ exclusive 3
}

space Slot {
    axis unsigned index ∈ exclusive 4
}

space Roster(point<Team> t) {
    axis unsigned slot ∈ exclusive 4
}

space SubRoster(point<Team> t, point<Roster(t)> s) {
    axis unsigned lane ∈ exclusive 2
}

space AllAssignments = ∑ t ∈ Team { Roster(t) }
space CompleteSchedules = ∏ t ∈ Team { Roster(t) }
space ArrowAfter = ∑ t ∈ Team { Roster(t) } → Slot
space ArrowBefore = Team → ∑ t ∈ Team { Roster(t) }
space ArrowInside = ∑ t ∈ Team { (Roster(t) → Slot) }
space RelAfter = ∑ t ∈ Team { Roster(t) } ↔ Slot
space Nested = ∑ t ∈ Team { ∏ s ∈ Roster(t) { SubRoster(t, s) } }
space RefinedDomain = ∑ t ∈ (Team { with id ≺ 2 }) { Roster(t) }
";
    let (en, _, _) = analyze_and_emit(source, "en", "en", FormatStyle::Preserve);
    let (la, _, _) = analyze_and_emit(source, "en", "la", FormatStyle::Preserve);
    for expected in [
        "space AllAssignments = ∑ t ∈ Team { Roster(t) }",
        "space CompleteSchedules = ∏ t ∈ Team { Roster(t) }",
        "space ArrowAfter = ∑ t ∈ Team { Roster(t) } → Slot",
        "space ArrowBefore = Team → ∑ t ∈ Team { Roster(t) }",
        "space ArrowInside = ∑ t ∈ Team { (Roster(t) → Slot) }",
        "space RelAfter = ∑ t ∈ Team { Roster(t) } ↔ Slot",
        "space Nested = ∑ t ∈ Team { ∏ s ∈ Roster(t) { SubRoster(t, s) } }",
        "space RefinedDomain = ∑ t ∈ (Team { with id ≺ 2 }) { Roster(t) }",
    ] {
        assert!(en.contains(expected), "missing `{expected}` in:\n{en}");
    }
    for expected in [
        "spatium AllAssignments = ∑ t ∈ Team { Roster(t) }",
        "spatium CompleteSchedules = ∏ t ∈ Team { Roster(t) }",
        "spatium ArrowAfter = ∑ t ∈ Team { Roster(t) } → Slot",
        "spatium ArrowBefore = Team → ∑ t ∈ Team { Roster(t) }",
        "spatium ArrowInside = ∑ t ∈ Team { (Roster(t) → Slot) }",
        "spatium RelAfter = ∑ t ∈ Team { Roster(t) } ↔ Slot",
        "spatium Nested = ∑ t ∈ Team { ∏ s ∈ Roster(t) { SubRoster(t, s) } }",
        "spatium RefinedDomain = ∑ t ∈ (Team { cum id ≺ 2 }) { Roster(t) }",
    ] {
        assert!(la.contains(expected), "missing `{expected}` in:\n{la}");
    }
    let (again, _, _) = analyze_and_emit(&la, "la", "en", FormatStyle::Preserve);
    assert_eq!(en, again);
}

#[test]
fn space_binder_preserves_scoping_shadowing_and_bound_use_spans() {
    let source = "\
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space Leaf(point<Team> t) { axis unsigned lane ∈ exclusive 2 }
space Shadow = ∑ t ∈ Team { ∏ t ∈ Roster(t) { Leaf(t) } }
";
    let pack = load_pack("en");
    let mut parsed = radix_parser::parse(lex_with_locale_pack(source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(analysis.success(), "{:?}", analysis.diagnostics);

    let shadow = analysis
        .hir
        .as_ref()
        .expect("hir")
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(space) if parsed.interner.resolve(space.name) == "Shadow" => {
                Some(space)
            }
            _ => None,
        })
        .expect("Shadow space");
    let Some(HirSpaceExpr {
        kind:
            HirSpaceExprKind::Binder {
                binder_def_id: outer_def,
                binder_span: outer_span,
                body: outer_body,
                ..
            },
        ..
    }) = shadow.derived.as_ref()
    else {
        panic!("expected outer binder");
    };
    assert_eq!(
        &source[outer_span.start as usize..outer_span.end as usize],
        "t"
    );
    let HirSpaceExprKind::Binder {
        binder_def_id: inner_def,
        binder_span: inner_span,
        domain: inner_domain,
        body: inner_body,
        ..
    } = &outer_body.kind
    else {
        panic!("expected inner binder");
    };
    assert_ne!(
        *outer_def, *inner_def,
        "shadowing binder must get distinct DefId"
    );
    assert_eq!(
        &source[inner_span.start as usize..inner_span.end as usize],
        "t"
    );
    // Domain `Roster(t)` must reference the OUTER binder `t` with exact source span.
    let HirSpaceExprKind::Apply {
        args: domain_args, ..
    } = &inner_domain.kind
    else {
        panic!("expected Roster(t) apply");
    };
    let HirExpressionKind::Path(domain_use_def) = domain_args[0].kind else {
        panic!(
            "expected Path(t) in inner domain: {:?}",
            domain_args[0].kind
        );
    };
    assert_eq!(domain_use_def, *outer_def);
    assert_eq!(
        &source[domain_args[0].span.start as usize..domain_args[0].span.end as usize],
        "t"
    );
    // Body `Leaf(t)` must reference the INNER binder `t` with exact source span.
    let HirSpaceExprKind::Apply {
        args: body_args, ..
    } = &inner_body.kind
    else {
        panic!("expected Leaf(t) apply");
    };
    let HirExpressionKind::Path(body_use_def) = body_args[0].kind else {
        panic!("expected Path(t) in inner body: {:?}", body_args[0].kind);
    };
    assert_eq!(body_use_def, *inner_def);
    assert_eq!(
        &source[body_args[0].span.start as usize..body_args[0].span.end as usize],
        "t"
    );
}

#[test]
fn space_binder_rejects_non_space_body_and_out_of_scope_binder() {
    let pack = load_pack("en");
    let bare_binder = "\
space Team { axis unsigned id ∈ exclusive 3 }
space Bad = ∑ t ∈ Team { t }
";
    let mut parsed = radix_parser::parse(lex_with_locale_pack(bare_binder, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack.clone());
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(
        analysis
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::SpaceNameNotSpace)),
        "{:?}",
        analysis.diagnostics
    );

    let escaped = "\
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
space Bad = ∑ t ∈ Team { Roster(t) } × Roster(t)
";
    let mut parsed_esc = radix_parser::parse(lex_with_locale_pack(escaped, &pack));
    assert!(parsed_esc.success(), "{:?}", parsed_esc.errors);
    let mut config_esc = radix_semantic::PassConfig::base();
    config_esc.locale_pack = Some(pack);
    let analysis_esc = radix_semantic::analyze(
        &parsed_esc.program.take().unwrap(),
        &config_esc,
        &mut parsed_esc.interner,
    );
    assert!(
        !analysis_esc.success(),
        "out-of-scope binder use was accepted"
    );
}

#[test]
fn space_binder_live_point_operation_refused_and_numeric_sum_roundtrips() {
    let live_source = "\
space Team { axis unsigned id ∈ exclusive 3 }
space Roster(point<Team> t) { axis unsigned slot ∈ exclusive 4 }
fn ordinal(point<∑ t ∈ Team { Roster(t) }> p) → unsigned { return p.ordinal() }
";
    let pack = load_pack("en");
    let mut parsed = radix_parser::parse(lex_with_locale_pack(live_source, &pack));
    assert!(parsed.success(), "{:?}", parsed.errors);
    let mut config = radix_semantic::PassConfig::base();
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(
        &parsed.program.take().unwrap(),
        &config,
        &mut parsed.interner,
    );
    assert!(
        analysis.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::SpaceBinderLiveUnsupported)),
        "{:?}",
        analysis.diagnostics
    );

    let numeric = "fn total() → signed {\n    return ∑ from 1 … 4 let x ∴ x\n}\n";
    let (en, _, _) = analyze_and_emit(numeric, "en", "en", FormatStyle::Preserve);
    assert!(en.contains("∑ from 1 … 4 let x ∴ x"), "{en}");
}
