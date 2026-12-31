use super::compile::{canonical_type_shape, space_ref_shape};
use super::meaning::{first_meaning_difference, meaning_fingerprint, space_ref_debug};
use crate::driver::{
    AnalyzeRequest, AnalyzedModule, Config, ModuleImportContract, Session, analyze_source,
};
use crate::hir::{DefId, HirItemKind};
use crate::locale::LocalePack;
use radix_types::{
    IndexId, SpaceAxisValue, SpacePredicateBinOp, SpacePredicateExpr, SpacePredicateUnOp, SpaceRef,
    Type, TypeId,
};
use std::collections::BTreeSet;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_str(include_str!("../../../locale/en/pack.toml")).expect("load en pack")
}

fn analyze(name: &str, source: &str) -> AnalyzedModule {
    let pack = en_pack();
    let session = Session::new(Config::default().with_resolved_locale_pack(pack));
    analyze_source(
        &session,
        name,
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract::default(),
        },
    )
    .expect("analysis should succeed")
}

fn find_refined_point_type(analysis: &AnalyzedModule, fn_name: &str) -> (TypeId, SpaceRef) {
    for item in &analysis.hir.items {
        if let HirItemKind::Function(func) = &item.kind
            && analysis.interner.resolve(func.name) == fn_name
            && let Some(param_ty) = func.params.first().map(|param| param.ty)
            && let Type::Point(space) = analysis.types.get(param_ty)
        {
            return (param_ty, space.clone());
        }
    }
    panic!("expected refined point parameter on function `{fn_name}`");
}

fn source_with_refinement(padding: &str, clause: &str) -> String {
    format!(
        r#"space Patch<size Side> {{
    axis size edge ∈ [2, 4, 8]
    axis size channels ∈ [1, 3, 4]
    with Side % edge ≡ 0
    fn area() → size ∴ edge * channels
}}

{padding}fn read(point<Patch<size 8> {{ {clause} }}> p) → unsigned {{
    return (p.edge ↦ unsigned)
}}

main {{}}
"#
    )
}

fn predicate_le(value: i128) -> SpacePredicateExpr {
    SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::LtEq,
        lhs: Box::new(SpacePredicateExpr::Axis(0)),
        rhs: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(value))),
    }
}

#[test]
fn refined_point_predicates_produce_distinct_semantic_fingerprints() {
    let mut le_4 = analyze("le4.fab", &source_with_refinement("", "with edge ≼ 4"));
    let mut le_2 = analyze("le2.fab", &source_with_refinement("", "with edge ≼ 2"));
    let mut without_4 = analyze(
        "without4.fab",
        &source_with_refinement("", "without edge ≼ 4"),
    );

    let (ty_le_4, space_le_4) = find_refined_point_type(&le_4, "read");
    let (ty_le_2, space_le_2) = find_refined_point_type(&le_2, "read");
    let (ty_without_4, space_without_4) = find_refined_point_type(&without_4, "read");

    let (
        SpaceRef::Refine {
            span: span_le_4, ..
        },
        SpaceRef::Refine {
            span: span_le_2, ..
        },
        SpaceRef::Refine {
            span: span_without_4,
            ..
        },
    ) = (&space_le_4, &space_le_2, &space_without_4)
    else {
        panic!("expected SpaceRef::Refine on all three parameter types");
    };

    // NOTE: `radix-semantic` currently registers `space_refinement` only in
    // `resolve_and_check_hir_space_expr_inner` (point construction and mapping
    // operands) and `reconstruct_hir_space_expr`, not for bare parameter-type
    // annotations. Register normalized predicates matching each authored clause
    // so this test validates both semantic fingerprint renderers directly.
    le_4.types
        .register_space_refinement(*span_le_4, predicate_le(4));
    le_2.types
        .register_space_refinement(*span_le_2, predicate_le(2));
    without_4
        .types
        .register_space_refinement(*span_without_4, SpacePredicateExpr::not(predicate_le(4)));

    assert_ne!(
        space_ref_debug(&space_le_4, &le_4.types),
        space_ref_debug(&space_le_2, &le_2.types),
        "meaning space_ref_debug must distinguish `edge ≼ 4` from `edge ≼ 2`"
    );
    assert_ne!(
        space_ref_debug(&space_le_4, &le_4.types),
        space_ref_debug(&space_without_4, &without_4.types),
        "meaning space_ref_debug must distinguish `with` from `without`"
    );
    assert!(
        first_meaning_difference(&meaning_fingerprint(&le_4), &meaning_fingerprint(&le_2))
            .is_some(),
        "meaning_fingerprint must diverge when refinement predicate changes"
    );
    assert!(
        first_meaning_difference(
            &meaning_fingerprint(&le_4),
            &meaning_fingerprint(&without_4)
        )
        .is_some(),
        "meaning_fingerprint must diverge when refinement polarity changes"
    );

    assert_ne!(
        space_ref_shape(&le_4, &space_le_4, &mut BTreeSet::new()),
        space_ref_shape(&le_2, &space_le_2, &mut BTreeSet::new()),
        "compile space_ref_shape must distinguish `edge ≼ 4` from `edge ≼ 2`"
    );
    assert_ne!(
        canonical_type_shape(&le_4, ty_le_4, &mut BTreeSet::new()),
        canonical_type_shape(&le_2, ty_le_2, &mut BTreeSet::new()),
        "compile canonical_type_shape must distinguish `edge ≼ 4` from `edge ≼ 2`"
    );
    assert_ne!(
        canonical_type_shape(&le_4, ty_le_4, &mut BTreeSet::new()),
        canonical_type_shape(&without_4, ty_without_4, &mut BTreeSet::new()),
        "compile canonical_type_shape must distinguish `with` from `without`"
    );
}

#[test]
fn shifted_refine_span_with_same_predicate_keeps_identical_fingerprints() {
    let mut base = analyze("base.fab", &source_with_refinement("", "with edge ≼ 4"));
    let mut shifted = analyze(
        "shifted.fab",
        &source_with_refinement("\n\n    \n", "with edge ≼ 4"),
    );

    let (ty_base, space_base) = find_refined_point_type(&base, "read");
    let (ty_shifted, space_shifted) = find_refined_point_type(&shifted, "read");

    let (
        SpaceRef::Refine {
            span: span_base, ..
        },
        SpaceRef::Refine {
            span: span_shifted, ..
        },
    ) = (&space_base, &space_shifted)
    else {
        panic!("expected SpaceRef::Refine on both analyses");
    };
    assert_ne!(
        span_base, span_shifted,
        "test setup must shift refinement byte spans"
    );

    base.types
        .register_space_refinement(*span_base, predicate_le(4));
    shifted
        .types
        .register_space_refinement(*span_shifted, predicate_le(4));

    assert!(
        first_meaning_difference(&meaning_fingerprint(&base), &meaning_fingerprint(&shifted))
            .is_none(),
        "meaning_fingerprint must ignore shifted spans when predicates match"
    );
    assert_eq!(
        space_ref_shape(&base, &space_base, &mut BTreeSet::new()),
        space_ref_shape(&shifted, &space_shifted, &mut BTreeSet::new())
    );
    assert_eq!(
        canonical_type_shape(&base, ty_base, &mut BTreeSet::new()),
        canonical_type_shape(&shifted, ty_shifted, &mut BTreeSet::new())
    );
}

#[test]
fn missing_refinement_predicate_uses_defined_fallback_and_diverges() {
    let mut analysis = analyze("missing.fab", &source_with_refinement("", "with edge ≼ 4"));
    let (point_ty, space_ref) = find_refined_point_type(&analysis, "read");

    let SpaceRef::Refine { base, span } = space_ref.clone() else {
        panic!("expected SpaceRef::Refine");
    };
    analysis
        .types
        .register_space_refinement(span, predicate_le(4));

    let debug_present = space_ref_debug(&space_ref, &analysis.types);
    let shape_present = space_ref_shape(&analysis, &space_ref, &mut BTreeSet::new());
    let ty_shape_present = canonical_type_shape(&analysis, point_ty, &mut BTreeSet::new());

    let unregistered = SpaceRef::Refine {
        base,
        span: (99_999, 100_000),
    };
    let missing_ty = analysis.types.point(unregistered.clone());

    let debug_missing = space_ref_debug(&unregistered, &analysis.types);
    let shape_missing = space_ref_shape(&analysis, &unregistered, &mut BTreeSet::new());
    let ty_shape_missing = canonical_type_shape(&analysis, missing_ty, &mut BTreeSet::new());

    assert!(
        debug_missing.contains("predicate: <missing>"),
        "{debug_missing}"
    );
    assert!(shape_missing.contains(";<missing>>"), "{shape_missing}");
    assert_ne!(debug_present, debug_missing);
    assert_ne!(shape_present, shape_missing);
    assert_ne!(ty_shape_present, ty_shape_missing);
}

#[test]
fn predicate_renderers_handle_all_variants_and_resolve_handles() {
    let mut analysis = analyze(
        "variants.fab",
        r#"enum Kind {
    Alpha,
    Beta
}

space Grid<size N> {
    axis size x ∈ [1, 2, 4]
    axis string tag ∈ ["a", "b"]
    axis Kind kind ∈ [Kind.Alpha, Kind.Beta]
    fn area() → size ∴ x * N
}

fn inspect(point<Grid<size 4> { with x ≼ 2 }> p) → unsigned {
    return (p.x ↦ unsigned)
}

main {}
"#,
    );
    let (_ty, space_ref) = find_refined_point_type(&analysis, "inspect");
    let SpaceRef::Refine { base, .. } = space_ref else {
        panic!("expected SpaceRef::Refine");
    };

    let param_sym = analysis.interner.intern("N");
    let size_idx = analysis
        .types
        .intern_index(radix_types::IndexExpr::Param(param_sym));
    let text_sym = analysis.interner.intern("alpha");
    let alpha_def = analysis
        .hir
        .items
        .iter()
        .find_map(|item| {
            if let HirItemKind::Enum(enum_decl) = &item.kind {
                enum_decl.variants.first().map(|v| v.def_id)
            } else {
                None
            }
        })
        .expect("enum variant def_id");

    let complex_pred = |extra: SpacePredicateExpr| SpacePredicateExpr::Binary {
        op: SpacePredicateBinOp::And,
        lhs: Box::new(SpacePredicateExpr::Unary {
            op: SpacePredicateUnOp::Not,
            operand: Box::new(SpacePredicateExpr::InRange {
                value: Box::new(SpacePredicateExpr::Axis(0)),
                start: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::Int(1))),
                end: Box::new(SpacePredicateExpr::Value(SpaceAxisValue::SizeExpr(
                    size_idx,
                ))),
                inclusive: true,
                step: 1,
                negated: false,
            }),
        }),
        rhs: Box::new(SpacePredicateExpr::InList {
            value: Box::new(SpacePredicateExpr::Axis(1)),
            elements: vec![
                SpacePredicateExpr::Value(SpaceAxisValue::Text(text_sym)),
                SpacePredicateExpr::Value(SpaceAxisValue::EnumVariant(alpha_def)),
                SpacePredicateExpr::Value(SpaceAxisValue::FloatBits(
                    SpaceAxisValue::canonical_f64_bits(1.5),
                )),
                SpacePredicateExpr::Value(SpaceAxisValue::Bool(true)),
                SpacePredicateExpr::Value(SpaceAxisValue::Nil),
                extra,
            ],
            negated: false,
        }),
    };

    let span_a = (80_001, 80_002);
    let span_b = (80_003, 80_004);
    let span_bad = (80_005, 80_006);
    analysis.types.register_space_refinement(
        span_a,
        complex_pred(SpacePredicateExpr::Value(SpaceAxisValue::Int(10))),
    );
    analysis.types.register_space_refinement(
        span_b,
        complex_pred(SpacePredicateExpr::Value(SpaceAxisValue::Int(20))),
    );
    analysis.types.register_space_refinement(
        span_bad,
        SpacePredicateExpr::InList {
            value: Box::new(SpacePredicateExpr::Axis(2)),
            elements: vec![
                SpacePredicateExpr::Value(SpaceAxisValue::SizeExpr(IndexId(999_999))),
                SpacePredicateExpr::Value(SpaceAxisValue::Text(radix_lexer::Symbol(999_999))),
                SpacePredicateExpr::Value(SpaceAxisValue::EnumVariant(DefId(999_999))),
            ],
            negated: true,
        },
    );

    let ref_a = SpaceRef::Refine {
        base: base.clone(),
        span: span_a,
    };
    let ref_b = SpaceRef::Refine {
        base: base.clone(),
        span: span_b,
    };
    let ref_bad = SpaceRef::Refine {
        base,
        span: span_bad,
    };

    let debug_a = space_ref_debug(&ref_a, &analysis.types);
    let debug_b = space_ref_debug(&ref_b, &analysis.types);
    let shape_a = space_ref_shape(&analysis, &ref_a, &mut BTreeSet::new());
    let shape_b = space_ref_shape(&analysis, &ref_b, &mut BTreeSet::new());
    let shape_bad = space_ref_shape(&analysis, &ref_bad, &mut BTreeSet::new());

    assert_ne!(debug_a, debug_b);
    assert_ne!(shape_a, shape_b);
    assert!(
        shape_a.contains("size:N"),
        "expected resolved size param: {shape_a}"
    );
    assert!(
        shape_a.contains("text:\"alpha\""),
        "expected resolved text symbol: {shape_a}"
    );
    assert!(
        shape_a.contains("variant:Alpha"),
        "expected resolved enum variant: {shape_a}"
    );
    assert!(
        debug_a.contains(&format!("SizeExpr(IndexId({}))", size_idx.0)),
        "{debug_a}"
    );
    assert!(
        debug_a.contains(&format!("Text(Symbol({}))", text_sym.0)),
        "{debug_a}"
    );
    assert!(
        debug_a.contains(&format!("EnumVariant(DefId({}))", alpha_def.0)),
        "{debug_a}"
    );
    assert!(shape_bad.contains("size:<unknown>"), "{shape_bad}");
    assert!(shape_bad.contains("text:<unresolved>"), "{shape_bad}");
    assert!(shape_bad.contains("variant:<external>"), "{shape_bad}");
}

#[test]
fn projection_steps_and_types_distinguish_format_fingerprints() {
    use radix_types::SpacePredicateProjectionStep;

    let mut analysis = analyze(
        "projection_fingerprint.fab",
        "space Worker { axis size team ∈ 0‥4 }\n",
    );
    let space_def = analysis
        .hir
        .items
        .iter()
        .find_map(|item| matches!(item.kind, HirItemKind::Space(_)).then_some(item.def_id))
        .expect("Worker space def");
    let base = Box::new(SpaceRef::Named(space_def));
    let team_sym = analysis.interner.intern("team");
    let key_sym = analysis.interner.intern("key");
    let u_ty = analysis.types.primitive(radix_types::Primitive::Unsigned);
    let b_ty = analysis.types.primitive(radix_types::Primitive::Bool);

    let span_axis = (90_001, 90_002);
    let span_method = (90_003, 90_004);
    let span_ty = (90_005, 90_006);
    analysis.types.register_space_refinement(
        span_axis,
        SpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![SpacePredicateProjectionStep::Axis {
                order: 0,
                name: team_sym,
            }],
            ty: u_ty,
        },
    );
    analysis.types.register_space_refinement(
        span_method,
        SpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![SpacePredicateProjectionStep::Method {
                order: 0,
                name: key_sym,
            }],
            ty: u_ty,
        },
    );
    analysis.types.register_space_refinement(
        span_ty,
        SpacePredicateExpr::Projection {
            axis: 0,
            steps: vec![SpacePredicateProjectionStep::Axis {
                order: 0,
                name: team_sym,
            }],
            ty: b_ty,
        },
    );

    let ref_axis = SpaceRef::Refine {
        base: base.clone(),
        span: span_axis,
    };
    let ref_method = SpaceRef::Refine {
        base: base.clone(),
        span: span_method,
    };
    let ref_ty = SpaceRef::Refine {
        base,
        span: span_ty,
    };

    let shape_axis = space_ref_shape(&analysis, &ref_axis, &mut BTreeSet::new());
    let shape_method = space_ref_shape(&analysis, &ref_method, &mut BTreeSet::new());
    let shape_ty = space_ref_shape(&analysis, &ref_ty, &mut BTreeSet::new());
    assert_ne!(shape_axis, shape_method);
    assert_ne!(shape_axis, shape_ty);
    assert!(
        shape_axis.contains("projection<0;[axis:0:team];"),
        "{shape_axis}"
    );
    assert!(
        shape_method.contains("projection<0;[method:0:key];"),
        "{shape_method}"
    );

    let debug_axis = space_ref_debug(&ref_axis, &analysis.types);
    let debug_method = space_ref_debug(&ref_method, &analysis.types);
    let debug_ty = space_ref_debug(&ref_ty, &analysis.types);
    assert_ne!(debug_axis, debug_method);
    assert_ne!(debug_axis, debug_ty);
}

#[test]
fn relation_domains_format_idempotently_en_and_la() {
    use crate::driver::{FormatStyle, reemit_faber};
    use crate::locale::workspace_locale_pack_path;
    for (locale, source) in [
        (
            "en",
            "space A {}\nspace B {}\nspace R = A ↔ B\nfn f(point<(A → B) ↔ A> p) {}\n",
        ),
        (
            "la",
            "spatium A {}\nspatium B {}\nspatium R = A ↔ B\nfunctio f(punctum<(A → B) ↔ A> p) {}\n",
        ),
    ] {
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale)).unwrap();
        let session = Session::new(
            Config::default()
                .with_resolved_locale_pack(pack.clone())
                .with_format_style(FormatStyle::Common),
        );
        let once = reemit_faber(&session, &pack, "relation.fab", source);
        assert!(once.success(), "{:?}", once.diagnostics);
        let code = once.output.unwrap().code;
        let twice = reemit_faber(&session, &pack, "relation.fab", &code);
        assert!(twice.success(), "{:?}", twice.diagnostics);
        assert_eq!(code, twice.output.unwrap().code);
    }
}

#[test]
fn composite_mapping_corpus_formats_idempotently_en_and_la() {
    use crate::driver::{FormatStyle, reemit_faber};
    use crate::locale::workspace_locale_pack_path;
    let cases = [
        ("en", "corpus/behavior/composite-mapping-config/main.fab"),
        ("la", "corpus/behavior/composite-mapping-config-la/main.fab"),
        (
            "en",
            "corpus/behavior/composite-mapping-inverse-budget/main.fab",
        ),
        ("en", "corpus/product/composite-mapping-import/domain.fab"),
    ];
    for (locale, rel_path) in cases {
        let path = format!("{}/../../{rel_path}", env!("CARGO_MANIFEST_DIR"));
        let raw = std::fs::read_to_string(&path).expect("read corpus fixture");
        let pack = LocalePack::from_toml_path(workspace_locale_pack_path(locale))
            .expect("load locale pack");
        let config = Config::default()
            .with_resolved_locale_pack(pack.clone())
            .with_format_style(FormatStyle::Common);
        let session = Session::new(config);
        let once = reemit_faber(&session, &pack, &path, &raw);
        assert!(
            once.success(),
            "common format pass 1 failed for {rel_path}: {:?}",
            once.diagnostics
        );
        let once_code = once.output.expect("pass 1 output").code;
        let twice = reemit_faber(&session, &pack, &path, &once_code);
        assert!(
            twice.success(),
            "common format pass 2 failed for {rel_path}: {:?}",
            twice.diagnostics
        );
        let twice_code = twice.output.expect("pass 2 output").code;
        assert_eq!(
            once_code, twice_code,
            "common format must be idempotent for {rel_path}\n--- once ---\n{once_code}\n--- twice ---\n{twice_code}"
        );
        if let Some((_, body)) = raw.split_once("+++ faber\n") {
            assert_eq!(
                body, once_code,
                "corpus fixture {rel_path} should match common format output\n--- authored ---\n{body}\n--- formatted ---\n{once_code}"
            );
        }
    }
}

#[test]
fn family_apply_fingerprints_include_witness_and_constant_predicate() {
    use radix_types::{AppliedArg, SpaceApplicationWitness, SpaceDomainSpec, SpaceWitnessArg};

    let mut analysis = analyze(
        "family_fp.fab",
        r#"space Team {
    axis unsigned id ∈ exclusive 2
}

space Worker<size N>(point<Team> team) {
    axis unsigned slot ∈ exclusive N
}

main {}
"#,
    );
    let team_def = analysis
        .hir
        .items
        .iter()
        .find(|item| {
            matches!(&item.kind, HirItemKind::Space(s) if analysis.interner.resolve(s.name) == "Team")
        })
        .expect("Team")
        .def_id;
    let worker_def = analysis
        .hir
        .items
        .iter()
        .find(|item| {
            matches!(&item.kind, HirItemKind::Space(s) if analysis.interner.resolve(s.name) == "Worker")
        })
        .expect("Worker")
        .def_id;
    let team_point = analysis.types.point(SpaceRef::Named(team_def));
    let eight = analysis
        .types
        .intern_index(radix_types::IndexExpr::Literal(8));
    let make_witness = |arg_def: DefId, pred: SpacePredicateExpr| SpaceApplicationWitness {
        root_def_id: worker_def,
        generic_args: vec![AppliedArg::Size(eight)],
        value_args: vec![SpaceWitnessArg {
            def_id: arg_def,
            ty: team_point,
        }],
        dependent_value_args: vec![],
        constant_domain: Some(SpaceDomainSpec {
            space_def_id: worker_def,
            type_param_names: vec![],
            axes: vec![],
            methods: vec![],
            predicate: pred,
        }),
    };

    let span_a = (100, 110);
    let span_b = (120, 130);
    let span_c = (140, 150);
    let span_missing = (160, 170);
    analysis
        .types
        .register_space_application(span_a, make_witness(DefId(9001), predicate_le(4)));
    analysis
        .types
        .register_space_application(span_b, make_witness(DefId(9001), predicate_le(2)));
    analysis
        .types
        .register_space_application(span_c, make_witness(DefId(9002), predicate_le(4)));

    let app_ref = |span| SpaceRef::Apply {
        base: Box::new(SpaceRef::Named(worker_def)),
        span,
    };
    assert_ne!(
        space_ref_debug(&app_ref(span_a), &analysis.types),
        space_ref_debug(&app_ref(span_b), &analysis.types),
        "meaning fingerprint must distinguish constant-domain predicates inside SpaceRef::Apply"
    );
    assert_ne!(
        space_ref_debug(&app_ref(span_a), &analysis.types),
        space_ref_debug(&app_ref(span_c), &analysis.types),
        "meaning fingerprint must distinguish witness DefIds inside SpaceRef::Apply"
    );
    assert!(space_ref_debug(&app_ref(span_missing), &analysis.types).contains("<missing>"));

    let mut active = BTreeSet::new();
    assert_ne!(
        space_ref_shape(&analysis, &app_ref(span_a), &mut active),
        space_ref_shape(&analysis, &app_ref(span_b), &mut active),
        "compile fingerprint must distinguish constant-domain predicates inside SpaceRef::Apply"
    );
    assert!(space_ref_shape(&analysis, &app_ref(span_missing), &mut active).contains("<missing>"));
}
