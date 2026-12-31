//! Semantic resolution and HIR lowering tests for computational spaces (`spatium` / `space`).
//!
//! Covers issue #3029 requirements:
//! - Imported domain resolution to its defining `DefId` across `FileInterface` boundaries,
//!   including namespace alias unification and selective imports.
//! - Same-named axis distinction: unrelated axes with identical spelling retain distinct
//!   resolved `DefId`s within a module and across modules.
//! - Targeted localized diagnostics (`E1995`–`E2000`, `E0559`): unknown space, non-space name
//!   in space position, bare space in value type position, duplicate space/axis/method, and
//!   cyclic derived space definitions.
//! - HIR structure and visitor traversal: declaration-order axes separate from lookup maps,
//!   constraint polarity, zero-arg methods, unexpanded derived algebra/refinements, point
//!   constructors, and `HirVisitor` / `HirVisitorMut` coverage of constraints and methods.

use std::collections::BTreeMap;

use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{
    HirVisitor, HirVisitorMut, walk_expr, walk_expr_mut, walk_space, walk_space_constraint,
    walk_space_constraint_mut, walk_space_expr, walk_space_expr_mut, walk_space_method,
    walk_space_method_mut, walk_space_mut,
};
use radix_hir::{
    DefId, HirExpression, HirExpressionKind, HirItemKind, HirSpaceConstraint, HirSpaceDecl,
    HirSpaceExprKind, HirSpaceMethod,
};
use radix_syntax::{GenericParamKind, SpaceBinOp, SpaceConstraintPolarity};
use radix_types::SpaceRef;

use crate::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceGenericParam, InterfaceLibraryIdentity,
    InterfaceSpaceAxis, InterfaceSpaceExport, InterfaceSpaceMethod, InterfaceTypeSnapshot,
};
use crate::passes::visibility_annotation::VisibilityTier;
use crate::test_support::{
    AnalyzedFixture, analyze_ok_la, analyze_source_la, analyze_source_with_import_contract_la,
    args_have_no_legacy_message,
};
use crate::{Primitive, SymbolKind, Type};

fn expect_diagnostic<'a>(
    fixture: &'a AnalyzedFixture,
    id: DiagnosticId,
) -> &'a crate::SemanticError {
    let diag = fixture
        .result
        .diagnostics
        .iter()
        .find(|d| d.diagnostic_id == Some(id))
        .unwrap_or_else(|| {
            panic!(
                "expected diagnostic {id:?}, got: {:?}",
                fixture.result.diagnostics
            )
        });
    assert!(
        args_have_no_legacy_message(&diag.args),
        "space diagnostic should use structured args without legacy prose: {:?}",
        diag.args
    );
    diag
}

#[test]
fn relation_space_retains_ordered_endpoints_and_refuses_use() {
    let fixture = analyze_ok_la(
        "spatium A {}\nspatium B {}\nspatium R = A ↔ B\nspatium S = B ↔ A\nfunctio f(punctum<A ↔ B> x) {}\n",
    );
    let (a, _) = find_space(&fixture, "A");
    let (b, _) = find_space(&fixture, "B");
    let (r, _) = find_space(&fixture, "R");
    let (s, _) = find_space(&fixture, "S");
    assert_eq!(
        fixture.result.types.space_relation(r),
        Some(&SpaceRef::Relation {
            left: Box::new(SpaceRef::Named(a)),
            right: Box::new(SpaceRef::Named(b))
        })
    );
    assert_eq!(
        fixture.result.types.space_relation(s),
        Some(&SpaceRef::Relation {
            left: Box::new(SpaceRef::Named(b)),
            right: Box::new(SpaceRef::Named(a))
        })
    );
    let used = analyze_source_la(
        "spatium A {}\nspatium R = A ↔ A\nfunctio f() → signatus { redde R.rank() }\n",
    );
    expect_diagnostic(&used, DiagnosticId::SpaceRelationNotImplemented);
}

#[test]
fn function_space_retains_named_and_nested_operands() {
    let fixture = analyze_ok_la(
        "spatium A {}\nspatium B {}\nspatium F = A → B\nspatium G = A → F\nfunctio f(punctum<A → B> x) {}\n",
    );
    let (a, _) = find_space(&fixture, "A");
    let (b, _) = find_space(&fixture, "B");
    let (f, _) = find_space(&fixture, "F");
    let (g, _) = find_space(&fixture, "G");
    let types = &fixture.result.types;
    let f_mapping = types.space_mapping(f).expect("mapping metadata");
    assert_eq!(f_mapping.domain, SpaceRef::Named(a));
    assert_eq!(f_mapping.codomain, SpaceRef::Named(b));
    assert_eq!(types.space_mapping(g).unwrap().codomain, SpaceRef::Named(f));
    assert!(types.space_domain(f).is_none());
}

#[test]
fn function_space_counts_admitted_members() {
    let mut fixture = analyze_ok_la(
        "spatium A { axis magnitudo x ∈ [0, 1, 2] }\nspatium B { axis magnitudo y ∈ [0, 1] }\nspatium D = A { sine x ≡ 1 }\nspatium F = A → B\nspatium G = D → B\nspatium H = (A × B) → B\n",
    );
    let (f, _) = find_space(&fixture, "F");
    let (g, _) = find_space(&fixture, "G");
    let (h, _) = find_space(&fixture, "H");
    let mut arena = radix_types::space_expr::SpaceExprArena::default();
    for (id, expected) in [(f, 8_u128), (g, 4), (h, 64)] {
        let count = radix_types::space_mapping::member_count(
            &SpaceRef::Named(id),
            &mut fixture.result.types,
            &mut arena,
        )
        .unwrap()
        .unwrap();
        let radix_types::space_expr::SpaceMemberCount::Exact(count) = count else {
            panic!("expected exact mapping member count");
        };
        assert_eq!(
            arena.materialize(count, 128),
            Some(radix_types::space_count::SpaceCount::from(expected))
        );
    }
}

#[test]
fn function_space_numeric_count_queries_respect_budget_and_refusals() {
    fn analyze_source_en(source: &str) -> AnalyzedFixture {
        let mut config = crate::PassConfig::for_checking();
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        crate::test_support::analyze_source_with_config(source, config)
    }
    fn analyze_ok_en(source: &str) {
        let fixture = analyze_source_en(source);
        assert!(fixture.success(), "{:?}", fixture.result.diagnostics);
    }
    let prefix = "space A { axis size x ∈ 0 ‥ 1024 }\nspace Bit { axis size y ∈ 0 ‥ 2 }\nspace F = A → Bit\n";
    analyze_ok_en(&format!(
        "{prefix} main {{\n let unsigned[1025] n ← F.length()\n let unsigned[1025] c ← F.capacity()\n }}"
    ));
    let narrow = analyze_source_en(&format!(
        "{prefix} main {{ let unsigned[1024] n ← F.length() }}"
    ));
    expect_diagnostic(&narrow, DiagnosticId::IntLiteralOutOfRange);
    let wider = "space A { axis size x ∈ 0 ‥ 65535 }\nspace Bit { axis size y ∈ 0 ‥ 2 }\nspace F = A → Bit\nmain { let inf n ← F.length() }";
    analyze_ok_en(wider);
    let huge = "space A { axis size x ∈ 0 ‥ 131072 }\nspace Bit { axis size y ∈ 0 ‥ 2 }\nspace F = A → Bit\n";
    analyze_ok_en(huge);
    let refused = analyze_source_en(&format!("{huge} main {{ let inf n ← F.length() }}"));
    expect_diagnostic(&refused, DiagnosticId::SpaceCountBudgetExceeded);
    let deferred = analyze_source_en(
        "space D {\n axis size x ∈ 0 ‥ 65537\n with x ≡ 1\n}\nspace Bit { axis size y ∈ 0 ‥ 2 }\nspace F = D → Bit\nmain { let inf n ← F.length() }",
    );
    expect_diagnostic(&deferred, DiagnosticId::SpaceCountPredicateDeferred);
    let symbolic = analyze_source_en(
        "space A<size N> { axis size x ∈ 0 ‥ N }\nspace Bit { axis size y ∈ 0 ‥ 2 }\nspace F<size N> = A<size N> → Bit\nmain { let inf n ← F.length() }",
    );
    expect_diagnostic(&symbolic, DiagnosticId::SpaceCountUnresolved);
    let unsupported = analyze_source_en(&format!(
        "{prefix} main {{ let unsigned[64] n ← F.rank() }}"
    ));
    expect_diagnostic(&unsupported, DiagnosticId::SpaceMappingNotImplemented);
}

#[test]
fn function_space_rejects_invalid_operands_and_cycles() {
    let unknown = analyze_source_la("spatium A {}\nspatium F = A → Missing\n");
    expect_diagnostic(&unknown, DiagnosticId::SpaceUnknown);
    let cycle = analyze_source_la("spatium A {}\nspatium F = A → F\n");
    expect_diagnostic(&cycle, DiagnosticId::SpaceDerivedCycle);
    let operation = analyze_source_la("spatium A {}\nspatium F = A → A\nspatium G = F × A\n");
    expect_diagnostic(&operation, DiagnosticId::SpaceMappingNotImplemented);
    let inline_operation =
        analyze_source_la("spatium A {}\nfunctio f(punctum<(A → A) × A> p) {}\n");
    expect_diagnostic(&inline_operation, DiagnosticId::SpaceMappingNotImplemented);
    let arity = analyze_source_la(
        "spatium A<magnitudo N> { axis magnitudo x ∈ 0 ‥ N }\nspatium F<magnitudo N> = A<magnitudo N> → A<magnitudo N>\nspatium G = F<magnitudo 1, magnitudo 2>\n",
    );
    expect_diagnostic(&arity, DiagnosticId::GenericArgumentArityMismatch);
    for body in [
        "functio rel() → bivalens { redde F ⊆ F }",
        "functio walk() → signatus { redde reducta via summa ex F sit p ∴ 1 }",
    ] {
        let fixture = analyze_source_la(&format!("spatium A {{}}\nspatium F = A → A\n{body}\n"));
        expect_diagnostic(&fixture, DiagnosticId::SpaceMappingNotImplemented);
    }
}

#[test]
fn function_space_specialized_alias_preserves_arguments() {
    let mut fixture = analyze_ok_la(
        "spatium A<magnitudo N> { axis magnitudo x ∈ 0 ‥ N }\nspatium B { axis magnitudo y ∈ [0, 1] }\nspatium Maps<magnitudo N> = A<magnitudo N> → B\nspatium Four = Maps<magnitudo 4>\n",
    );
    let (four, _) = find_space(&fixture, "Four");
    assert!(
        fixture
            .result
            .types
            .space_mapping(four)
            .unwrap()
            .alias
            .is_some()
    );
    let mut arena = radix_types::space_expr::SpaceExprArena::default();
    let count = radix_types::space_mapping::member_count(
        &SpaceRef::Named(four),
        &mut fixture.result.types,
        &mut arena,
    )
    .unwrap()
    .unwrap();
    let radix_types::space_expr::SpaceMemberCount::Exact(count) = count else {
        panic!("expected exact count")
    };
    assert_eq!(
        arena.materialize(count, 128),
        Some(radix_types::space_count::SpaceCount::from(16_u128))
    );
}

fn find_space<'a>(fixture: &'a AnalyzedFixture, name: &str) -> (DefId, &'a HirSpaceDecl) {
    let hir = fixture.result.hir.as_ref().expect("expected lowered HIR");
    for item in &hir.items {
        if let HirItemKind::Space(space) = &item.kind
            && fixture.interner.resolve(space.name) == name
        {
            return (item.def_id, space);
        }
    }
    panic!("space `{name}` not found in HIR");
}

#[test]
fn field_type_preserves_domain_element_and_layout_identity() {
    let fixture = analyze_ok_la(
        "spatium A { axis magnitudo n ∈ ante 4 }\nspatium B { axis magnitudo n ∈ ante 4 }\nfunctio f(ager<A, f32> a, ager<B, f32> b, ager<A, f32, via masked> c, ager<A, f64> d, ager<A, f32, via compact> e) {}\n",
    );
    let hir = fixture.result.hir.as_ref().unwrap();
    let f = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if fixture.interner.resolve(f.name) == "f" => Some(f),
            _ => None,
        })
        .unwrap();
    let types = &fixture.result.types;
    let ids: Vec<_> = f.params.iter().map(|p| p.ty).collect();
    assert!(types.equals(ids[0], ids[4]));
    for other in &ids[1..4] {
        assert!(!types.equals(ids[0], *other));
        assert!(!types.is_assignable(ids[0], *other));
    }
}

#[test]
fn field_type_rejects_non_scalar_payloads() {
    let fixture = analyze_source_la("spatium A {}\nfunctio f(ager<A, lista<f32>> x) {}\n");
    expect_diagnostic(&fixture, DiagnosticId::FieldElementUnsupported);
}

#[test]
fn field_type_rejects_unnamed_domain_expression() {
    let fixture =
        analyze_source_la("spatium A {}\nspatium B {}\nfunctio f(ager<A × B, f32> x) {}\n");
    expect_diagnostic(&fixture, DiagnosticId::FieldDomainInvalid);
}

#[test]
fn field_type_checks_valid_indexing_and_records_fact() {
    let fixture = analyze_ok_la(
        "spatium A {}\nfunctio f(ager<A, f32> x, punctum<A> p) → f32 { redde x[p] }\n",
    );
    assert_eq!(fixture.result.shape_obligations.field_accesses.len(), 1);
    let fact = fixture
        .result
        .shape_obligations
        .field_accesses
        .values()
        .next()
        .unwrap();
    assert!(!fact.is_write);
    assert_eq!(fact.layout, radix_types::FieldLayout::Compact);
    assert!(
        fixture
            .result
            .types
            .space_refs_equal(&fact.key_domain, &fact.field_domain)
    );
}

#[test]
fn field_subset_indexing_translates_local_ordinal_to_parent_position() {
    let fixture = analyze_ok_la(
        r#"
spatium Operarius {
    axis magnitudo id ∈ [10, 20, 30]
}
spatium Senior = Operarius {
    sine id ≡ 20
}
functio lege_compact(ager<Operarius, f32> op) → f32 {
    sit punctum<Senior> s ← Senior[1]
    redde op[s]
}
functio lege_masked(ager<Operarius, f32, via masked> op) → f32 {
    sit punctum<Senior> s ← Senior[1]
    redde op[s]
}
functio scribe_compact(varia ager<Operarius, f32> op, f32 v) {
    sit punctum<Senior> s ← Senior[1]
    op[s] ← v
}
"#,
    );
    let facts: Vec<_> = fixture
        .result
        .shape_obligations
        .field_accesses
        .values()
        .collect();
    assert_eq!(facts.len(), 3, "expected 3 field access facts: {facts:?}");

    let compact_read = facts
        .iter()
        .find(|f| !f.is_write && f.layout == radix_types::FieldLayout::Compact)
        .expect("compact read fact");
    assert_eq!(
        compact_read.translated_address,
        Some(radix_types::FieldAddress::CompactOrdinal(
            radix_types::MemberOrdinal(2)
        ))
    );

    let masked_read = facts
        .iter()
        .find(|f| !f.is_write && f.layout == radix_types::FieldLayout::Masked)
        .expect("masked read fact");
    assert_eq!(
        masked_read.translated_address,
        Some(radix_types::FieldAddress::MaskedPosition {
            dense_position: radix_types::DensePosition(2),
            axis_indices: vec![2],
        })
    );

    let compact_write = facts
        .iter()
        .find(|f| f.is_write && f.layout == radix_types::FieldLayout::Compact)
        .expect("compact write fact");
    assert_eq!(
        compact_write.translated_address,
        Some(radix_types::FieldAddress::CompactOrdinal(
            radix_types::MemberOrdinal(2)
        ))
    );
}

#[test]
fn field_indexing_rejects_unrelated_unproved_and_invalid_keys() {
    let unrelated = analyze_source_la(
        r#"
spatium TurmaA { axis magnitudo locus ∈ ante 4 }
spatium TurmaB { axis magnitudo locus ∈ ante 4 }
functio f(ager<TurmaA, f32> a, punctum<TurmaB> b) → f32 { redde a[b] }
"#,
    );
    expect_diagnostic(&unrelated, DiagnosticId::FieldKeyDomainMismatch);

    let non_point = analyze_source_la(
        r#"
spatium TurmaA { axis magnitudo locus ∈ ante 4 }
functio f(ager<TurmaA, f32> a) → f32 { redde a[1] }
"#,
    );
    expect_diagnostic(&non_point, DiagnosticId::FieldKeyMustBePoint);

    let unproved = analyze_source_la(
        r#"
spatium Operarius { axis magnitudo id ∈ [10, 20, 30] }
spatium Senior = Operarius { sine id ≡ 20 }
functio f(ager<Senior, f32> s, punctum<Operarius> w) → f32 { redde s[w] }
"#,
    );
    expect_diagnostic(&unproved, DiagnosticId::FieldKeyTransportUnproved);

    let excluded = analyze_source_la(
        r#"
spatium Operarius { axis magnitudo id ∈ [10, 20, 30] }
spatium Senior = Operarius { sine id ≡ 20 }
functio f(ager<Senior, f32> s) → f32 { redde s[Operarius[1]] }
"#,
    );
    expect_diagnostic(&excluded, DiagnosticId::SpacePointExcludedByPredicate);

    let disjoint = analyze_source_la(
        r#"
spatium Operarius { axis magnitudo id ∈ [10, 20, 30] }
spatium Media = Operarius { cum id ≡ 20 }
spatium Extrema = Operarius { sine id ≡ 20 }
functio f(ager<Extrema, f32> e, punctum<Media> m) → f32 { redde e[m] }
"#,
    );
    expect_diagnostic(&disjoint, DiagnosticId::SpacePointExcludedByPredicate);
}

#[test]
fn field_nested_component_preserves_original_domain() {
    let ok = analyze_ok_la(
        r#"
spatium Operarius { axis magnitudo id ∈ [10, 20, 30] }
spatium Senior = Operarius { sine id ≡ 20 }
spatium Alius { axis magnitudo id ∈ [10, 20, 30] }
spatium Ordo { axis punctum<Senior> qui ∈ Senior }
functio f(ager<Operarius, f32> op) → f32 {
    sit punctum<Ordo> o ← Ordo[1]
    redde op[o.qui]
}
"#,
    );
    let fact = ok
        .result
        .shape_obligations
        .field_accesses
        .values()
        .next()
        .unwrap();
    assert_eq!(
        fact.translated_address,
        Some(radix_types::FieldAddress::CompactOrdinal(
            radix_types::MemberOrdinal(2)
        ))
    );

    let bad_unrelated = analyze_source_la(
        r#"
spatium Operarius { axis magnitudo id ∈ [10, 20, 30] }
spatium Senior = Operarius { sine id ≡ 20 }
spatium Alius { axis magnitudo id ∈ [10, 20, 30] }
spatium Ordo { axis punctum<Senior> qui ∈ Senior }
functio f(ager<Alius, f32> a, punctum<Ordo> o) → f32 { redde a[o.qui] }
"#,
    );
    expect_diagnostic(&bad_unrelated, DiagnosticId::FieldKeyDomainMismatch);

    let bad_widened = analyze_source_la(
        r#"
spatium Operarius { axis magnitudo id ∈ [10, 20, 30] }
spatium Senior = Operarius { sine id ≡ 20 }
spatium Ordo { axis punctum<Operarius> qui ∈ Senior }
functio f(ager<Senior, f32> s, punctum<Ordo> o) → f32 { redde s[o.qui] }
"#,
    );
    expect_diagnostic(&bad_widened, DiagnosticId::FieldKeyTransportUnproved);
}

#[test]
fn field_writes_enforce_readonly_and_alias_checks() {
    let nonmut_param = analyze_source_la(
        r#"
spatium Operarius { axis magnitudo id ∈ [10, 20, 30] }
functio f(ager<Operarius, f32> op, punctum<Operarius> p) { op[p] ← 1.0 }
"#,
    );
    expect_diagnostic(&nonmut_param, DiagnosticId::AssignToNonmutTensorParam);

    let ref_param = analyze_source_la(
        r#"
spatium Operarius { axis magnitudo id ∈ [10, 20, 30] }
functio f(de ager<Operarius, f32> op, punctum<Operarius> p) { op[p] ← 1.0 }
"#,
    );
    expect_diagnostic(&ref_param, DiagnosticId::AssignThroughRef);

    let alias_ro = analyze_source_la(
        r#"
spatium Operarius { axis magnitudo id ∈ [10, 20, 30] }
functio f(ager<Operarius, f32> op, punctum<Operarius> p) {
    sit ager<Operarius, f32> alias ← op
    alias[p] ← 1.0
}
"#,
    );
    expect_diagnostic(&alias_ro, DiagnosticId::AssignToNonmutTensorParam);

    let writable = analyze_ok_la(
        r#"
spatium Operarius { axis magnitudo id ∈ [10, 20, 30] }
functio f(varia ager<Operarius, f32> op, punctum<Operarius> p, f32 v) { op[p] ← v }
"#,
    );
    let fact = writable
        .result
        .shape_obligations
        .field_accesses
        .values()
        .next()
        .unwrap();
    assert!(fact.is_write);

    let conflict = analyze_source_la(
        r#"
spatium Operarius { axis magnitudo id ∈ [10, 20, 30] }
functio f(varia ager<Operarius, f32> op, punctum<Operarius> p) → f32 {
    sit de ager<Operarius, f32> r ← op
    op[p] ← 1.0
    redde r[p]
}
"#,
    );
    assert!(
        conflict.result.diagnostics.iter().any(|d| d.is_error()),
        "expected borrow/alias error writing field while shared view is live, got: {:?}",
        conflict.result.diagnostics
    );
}

fn make_geom_interface() -> (FileInterface, BTreeMap<String, VisibilityTier>) {
    let mut interface = FileInterface::new();
    interface.identity = Some(InterfaceLibraryIdentity {
        provider: "pkg".to_owned(),
        package: Some("geom".to_owned()),
        module_path: vec!["grid".to_owned()],
    });
    interface.insert(FileExport {
        name: "Grid".to_owned(),
        kind: FileExportKind::Space(InterfaceSpaceExport {
            name: "Grid".to_owned(),
            params: vec![InterfaceGenericParam {
                name: "Tile".to_owned(),
                kind: GenericParamKind::Size,
                default: None,
                domain: None,
                domain_named: false,
            }],
            witness_kinds: vec![],
            value_params: vec![],
            axes: vec![
                InterfaceSpaceAxis {
                    name: "row".to_owned(),
                    ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
                },
                InterfaceSpaceAxis {
                    name: "col".to_owned(),
                    ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
                },
                InterfaceSpaceAxis {
                    name: "step".to_owned(),
                    ty: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
                },
            ],
            methods: vec![InterfaceSpaceMethod {
                name: "area".to_owned(),
                ret: InterfaceTypeSnapshot::Primitive(Primitive::Unsigned),
            }],
            is_derived: false,
            relation: None,
            mapping: None,
            domain: None,
            family: None,
            binder: None,
        }),
    });
    let exports = BTreeMap::from([("Grid".to_owned(), VisibilityTier::Public)]);
    (interface, exports)
}

#[test]
fn resolves_imported_space_across_modules_and_unifies_aliases() {
    let (iface, exports) = make_geom_interface();
    let fixture = analyze_source_with_import_contract_la(
        r#"
importa ex "./geom" g1
importa ex "./geom" g2
importa ex "./geom" sit { Grid }

spatium Local = g1.Grid<magnitudo 8> {
    cum col ≡ 2
}

functio make_point(punctum<g2.Grid<magnitudo 8>> p) → punctum<Grid<magnitudo 8>> {
    redde punctum<g1.Grid<magnitudo 8>> { row ← 1, col ← 2 } ex p
}
"#,
        BTreeMap::from([
            ("g1".to_owned(), exports.clone()),
            ("g2".to_owned(), exports.clone()),
            ("./geom".to_owned(), exports),
        ]),
        BTreeMap::from([
            ("g1".to_owned(), iface.clone()),
            ("g2".to_owned(), iface.clone()),
            ("./geom".to_owned(), iface),
        ]),
    );
    assert!(
        fixture.success(),
        "expected imported space resolution to succeed, diagnostics: {:?}",
        fixture.result.diagnostics
    );

    let g1_def = fixture
        .result
        .resolver
        .namespace_file_type_def(
            fixture.interner.lookup("g1").expect("g1"),
            fixture.interner.lookup("Grid").expect("Grid"),
        )
        .expect("g1.Grid def");
    let g2_def = fixture
        .result
        .resolver
        .namespace_file_type_def(
            fixture.interner.lookup("g2").expect("g2"),
            fixture.interner.lookup("Grid").expect("Grid"),
        )
        .expect("g2.Grid def");
    let direct_binding = fixture
        .result
        .resolver
        .lookup(fixture.interner.lookup("Grid").expect("Grid"))
        .expect("selective Grid binding");
    let direct_def = fixture
        .result
        .resolver
        .selective_import_nominal(direct_binding)
        .expect("selective Grid defining DefId");

    assert_eq!(
        g1_def, g2_def,
        "two aliases of same provider must share DefId"
    );
    assert_eq!(
        g1_def, direct_def,
        "selective import and namespace alias must resolve to same defining DefId"
    );
    assert_eq!(
        fixture
            .result
            .resolver
            .get_symbol(g1_def)
            .expect("symbol")
            .kind,
        SymbolKind::Space
    );

    // Imported axes preserve declaration order from module A (`row`, `col`, `step`).
    let axes = fixture.result.resolver.space_axes_for_def_id(g1_def);
    let axis_names: Vec<&str> = axes
        .iter()
        .map(|(_, sym)| fixture.interner.resolve(*sym))
        .collect();
    assert_eq!(axis_names, vec!["row", "col", "step"]);

    // Verify lowered HIR `Local` derived base points to `g1_def` without expanding combinations.
    let (_, local_space) = find_space(&fixture, "Local");
    let derived = local_space.derived.as_ref().expect("derived space expr");
    let HirSpaceExprKind::Refine { base, constraints } = &derived.kind else {
        panic!("expected Refine node, got {:?}", derived.kind);
    };
    assert_eq!(constraints.len(), 1);
    let HirSpaceExprKind::Specialize {
        base: spec_base, ..
    } = &base.kind
    else {
        panic!(
            "expected Specialize node inside Refine, got {:?}",
            base.kind
        );
    };
    let HirSpaceExprKind::Named { def_id, .. } = spec_base.kind else {
        panic!("expected Named space node, got {:?}", spec_base.kind);
    };
    assert_eq!(def_id, Some(g1_def));
}

#[test]
fn distinguishes_same_name_axes_across_spaces_and_modules() {
    let (iface, exports) = make_geom_interface();
    let fixture = analyze_source_with_import_contract_la(
        r#"
importa ex "./geom" geom

spatium Alpha {
    axis magnitudo step ∈ [1, 2, 4]
    axis magnitudo rank ∈ [0, 1]
    cum step ≻ rank
    functio doubled() → magnitudo ∴ step * 2
}

spatium Beta {
    axis magnitudo step ∈ [8, 16]
    sine step ≡ 8
    functio doubled() → magnitudo ∴ step + 1
}

spatium AlphaRef = Alpha {
    cum step ≡ 2
}

spatium ImportedRef = geom.Grid<magnitudo 8> {
    cum step ≡ 1
}
"#,
        BTreeMap::from([("geom".to_owned(), exports)]),
        BTreeMap::from([("geom".to_owned(), iface)]),
    );
    assert!(
        fixture.success(),
        "expected same-name axis fixture to succeed, diagnostics: {:?}",
        fixture.result.diagnostics
    );

    let (alpha_def, alpha_hir) = find_space(&fixture, "Alpha");
    let (beta_def, beta_hir) = find_space(&fixture, "Beta");
    let geom_grid_def = fixture
        .result
        .resolver
        .namespace_file_type_def(
            fixture.interner.lookup("geom").expect("geom"),
            fixture.interner.lookup("Grid").expect("Grid"),
        )
        .expect("geom.Grid");

    let step_sym = fixture.interner.lookup("step").expect("step");
    let alpha_step = alpha_hir.axis_lookup[&step_sym];
    let beta_step = beta_hir.axis_lookup[&step_sym];
    let geom_step = fixture
        .result
        .resolver
        .space_axis_def_id(geom_grid_def, step_sym)
        .expect("geom.Grid.step");

    assert_ne!(
        alpha_step, beta_step,
        "Alpha.step and Beta.step must have distinct DefIds"
    );
    assert_ne!(
        alpha_step, geom_step,
        "Alpha.step and geom.Grid.step must have distinct DefIds"
    );
    assert_ne!(
        beta_step, geom_step,
        "Beta.step and geom.Grid.step must have distinct DefIds"
    );

    assert_eq!(alpha_hir.axes[0].def_id, alpha_step);
    assert_eq!(beta_hir.axes[0].def_id, beta_step);

    // Methods named identically across spaces also get distinct DefIds.
    let doubled_sym = fixture.interner.lookup("doubled").expect("doubled");
    assert_ne!(
        alpha_hir.method_lookup[&doubled_sym], beta_hir.method_lookup[&doubled_sym],
        "same-named methods in distinct spaces must have distinct DefIds"
    );
    assert_ne!(alpha_def, beta_def);
}

#[test]
fn preserves_axis_order_constraints_derived_algebra_and_visitor_reach() {
    let fixture = analyze_ok_la(
        r#"
spatium Ordered {
    axis magnitudo zeta ∈ [10, 20]
    axis magnitudo alpha ∈ [1, 2]
    axis magnitudo mid ∈ [5, 6]

    cum zeta ≻ alpha
    sine mid ≡ 6 et alpha ≡ 1

    functio span() → magnitudo ∴ zeta - alpha
    functio check() → bivalens ∴ alpha ≺ mid
}

spatium Other {
    axis magnitudo k ∈ [0, 1]
}

spatium Combined = (Ordered × Other ∪ (Ordered × Other ∩ Ordered × Other) ∖ Ordered × Other) {
    cum zeta ≡ 20
}

functio build_point() → punctum<Ordered> {
    redde punctum<Ordered> { zeta ← 10, alpha ← 1, mid ← 5 }
}
"#,
    );

    let (_, ordered) = find_space(&fixture, "Ordered");

    // 1. Axis declaration order preserved (`zeta`, `alpha`, `mid`) separately from lookup map.
    let decl_order: Vec<&str> = ordered
        .axes
        .iter()
        .map(|a| fixture.interner.resolve(a.name))
        .collect();
    assert_eq!(decl_order, vec!["zeta", "alpha", "mid"]);
    assert_eq!(ordered.axes.len(), ordered.axis_lookup.len());
    for (idx, axis) in ordered.axes.iter().enumerate() {
        assert_eq!(axis.order as usize, idx);
        assert_eq!(ordered.axis_lookup[&axis.name], axis.def_id);
    }

    // 2. Constraints retain polarity in source order.
    assert_eq!(ordered.constraints.len(), 2);
    assert_eq!(
        ordered.constraints[0].polarity,
        SpaceConstraintPolarity::With
    );
    assert_eq!(
        ordered.constraints[1].polarity,
        SpaceConstraintPolarity::Without
    );

    // 3. Methods retain distinct DefIds separately from lookup map.
    assert_eq!(ordered.methods.len(), 2);
    assert_eq!(ordered.method_lookup.len(), 2);
    assert_ne!(ordered.methods[0].def_id, ordered.methods[1].def_id);

    // 4. Derived domain algebra retains AST structure without expanding combinations.
    let (_, combined) = find_space(&fixture, "Combined");
    let derived = combined.derived.as_ref().expect("Combined derived expr");
    let HirSpaceExprKind::Refine { base, constraints } = &derived.kind else {
        panic!(
            "expected top-level Refine in Combined, got {:?}",
            derived.kind
        );
    };
    assert_eq!(constraints.len(), 1);
    let HirSpaceExprKind::Paren(inner) = &base.kind else {
        panic!("expected Paren inside Refine, got {:?}", base.kind);
    };
    assert!(matches!(
        inner.kind,
        HirSpaceExprKind::Binary {
            op: SpaceBinOp::Difference,
            ..
        }
    ));
    let HirSpaceExprKind::Binary { left, right, .. } = &inner.kind else {
        panic!("expected difference")
    };
    assert!(matches!(
        right.kind,
        HirSpaceExprKind::Binary {
            op: SpaceBinOp::Product,
            ..
        }
    ));
    let HirSpaceExprKind::Binary {
        op: SpaceBinOp::Union,
        left: product,
        right: grouped,
    } = &left.kind
    else {
        panic!("expected union below difference")
    };
    assert!(matches!(
        product.kind,
        HirSpaceExprKind::Binary {
            op: SpaceBinOp::Product,
            ..
        }
    ));
    let HirSpaceExprKind::Paren(intersection) = &grouped.kind else {
        panic!("expected grouped intersection")
    };
    assert!(matches!(
        intersection.kind,
        HirSpaceExprKind::Binary {
            op: SpaceBinOp::Intersection,
            ..
        }
    ));

    // 5. PointConstruct node & Type::Point retained cleanly in function body.
    let hir = fixture.result.hir.as_ref().expect("hir");
    let build_fn = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) if fixture.interner.resolve(f.name) == "build_point" => {
                Some(f)
            }
            _ => None,
        })
        .expect("build_point function");
    let ret_ty = build_fn.ret_ty.expect("return type");
    assert!(
        matches!(
            fixture.result.types.get(ret_ty),
            Type::Point(SpaceRef::Named(_))
        ),
        "expected Type::Point(Named), got {:?}",
        fixture.result.types.get(ret_ty)
    );

    // 6. Both HirVisitor and HirVisitorMut reach space constraints, inline refinements, and methods.
    struct ReadAudit {
        constraints: usize,
        methods: usize,
        exprs_in_methods: usize,
        point_constructs: usize,
        in_method: bool,
    }
    impl HirVisitor for ReadAudit {
        fn visit_space_constraint(&mut self, constraint: &HirSpaceConstraint) {
            self.constraints += 1;
            walk_space_constraint(self, constraint);
        }
        fn visit_space_method(&mut self, method: &HirSpaceMethod) {
            self.methods += 1;
            self.in_method = true;
            walk_space_method(self, method);
            self.in_method = false;
        }
        fn visit_space(&mut self, space: &HirSpaceDecl) {
            walk_space(self, space);
        }
        fn visit_space_expr(&mut self, space: &radix_hir::HirSpaceExpr) {
            walk_space_expr(self, space);
        }
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.in_method {
                self.exprs_in_methods += 1;
            }
            if matches!(expr.kind, HirExpressionKind::PointConstruct { .. }) {
                self.point_constructs += 1;
            }
            walk_expr(self, expr);
        }
    }

    let mut audit = ReadAudit {
        constraints: 0,
        methods: 0,
        exprs_in_methods: 0,
        point_constructs: 0,
        in_method: false,
    };
    for item in &hir.items {
        audit.visit_item(item);
    }
    assert_eq!(
        audit.constraints, 3,
        "2 constraints on Ordered + 1 inline refine on Combined"
    );
    assert_eq!(audit.methods, 2, "2 methods on Ordered");
    assert!(
        audit.exprs_in_methods >= 2,
        "visitor must descend into method bodies"
    );
    assert_eq!(
        audit.point_constructs, 1,
        "visitor must visit PointConstruct"
    );

    struct MutAudit {
        constraints: usize,
        methods: usize,
        point_constructs: usize,
    }
    impl HirVisitorMut for MutAudit {
        fn visit_space_constraint_mut(&mut self, constraint: &mut HirSpaceConstraint) {
            self.constraints += 1;
            walk_space_constraint_mut(self, constraint);
        }
        fn visit_space_method_mut(&mut self, method: &mut HirSpaceMethod) {
            self.methods += 1;
            walk_space_method_mut(self, method);
        }
        fn visit_space_mut(&mut self, space: &mut HirSpaceDecl) {
            walk_space_mut(self, space);
        }
        fn visit_space_expr_mut(&mut self, space: &mut radix_hir::HirSpaceExpr) {
            walk_space_expr_mut(self, space);
        }
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if matches!(expr.kind, HirExpressionKind::PointConstruct { .. }) {
                self.point_constructs += 1;
            }
            walk_expr_mut(self, expr);
        }
    }

    let mut hir_mut = hir.clone();
    let mut mut_audit = MutAudit {
        constraints: 0,
        methods: 0,
        point_constructs: 0,
    };
    for item in &mut hir_mut.items {
        mut_audit.visit_item_mut(item);
    }
    assert_eq!(mut_audit.constraints, 3);
    assert_eq!(mut_audit.methods, 2);
    assert_eq!(mut_audit.point_constructs, 1);

    let unrelated = analyze_source_la(
        r#"
spatium X { axis magnitudo x ∈ [1, 2] }
spatium Y { axis magnitudo x ∈ [1, 2] }
spatium Bad = X ∩ Y
"#,
    );
    expect_diagnostic(&unrelated, DiagnosticId::SpaceSetIncompatible);
}

#[test]
fn emits_diagnostics_for_unresolved_non_space_and_bare_space_types() {
    let unknown = analyze_source_la(
        r#"
functio f(punctum<DoesNotExist> p) → vacuum {}
"#,
    );
    expect_diagnostic(&unknown, DiagnosticId::SpaceUnknown);

    let non_space = analyze_source_la(
        r#"
genus Box {}
functio f(punctum<Box> p) → vacuum {}
"#,
    );
    expect_diagnostic(&non_space, DiagnosticId::SpaceNameNotSpace);

    let bare_space_param = analyze_source_la(
        r#"
spatium Grid {
    axis magnitudo x ∈ [1, 2]
}
functio f(Grid g) → vacuum {}
"#,
    );
    expect_diagnostic(&bare_space_param, DiagnosticId::SpaceRequiresPointType);
}

#[test]
fn emits_diagnostics_for_duplicate_space_axis_method_and_derived_cycles() {
    let dup_space = analyze_source_la(
        r#"
spatium Dup {
    axis magnitudo x ∈ [1]
}
spatium Dup {
    axis magnitudo y ∈ [2]
}
"#,
    );
    expect_diagnostic(&dup_space, DiagnosticId::DuplicateDefinition);

    let dup_axis = analyze_source_la(
        r#"
spatium S {
    axis magnitudo x ∈ [1, 2]
    axis magnitudo x ∈ [3, 4]
}
"#,
    );
    expect_diagnostic(&dup_axis, DiagnosticId::SpaceDuplicateAxis);

    let dup_method = analyze_source_la(
        r#"
spatium S {
    axis magnitudo x ∈ [1, 2]
    functio area() → magnitudo ∴ x
    functio area() → magnitudo ∴ x * 2
}
"#,
    );
    expect_diagnostic(&dup_method, DiagnosticId::SpaceDuplicateMethod);

    let self_cycle = analyze_source_la(
        r#"
spatium SelfRef = SelfRef
"#,
    );
    expect_diagnostic(&self_cycle, DiagnosticId::SpaceDerivedCycle);

    let mutual_cycle = analyze_source_la(
        r#"
spatium Leaf {
    axis magnitudo x ∈ [1]
}
spatium A = B × Leaf
spatium B = A {
    cum x ≡ 1
}
"#,
    );
    expect_diagnostic(&mutual_cycle, DiagnosticId::SpaceDerivedCycle);
}

#[test]
fn function_space_mapping_rehydrates_from_authoritative_hir() {
    let fixture = analyze_ok_la(
        "spatium A { axis magnitudo x ∈ [0, 1, 2] }\nspatium B { axis magnitudo y ∈ [0, 1] }\nspatium D = A { sine x ≡ 1 }\nspatium F = D → B\nspatium G = B → F\n",
    );
    let (f, _) = find_space(&fixture, "F");
    let (g, _) = find_space(&fixture, "G");
    let mut restored = radix_types::TypeTable::from_snapshot(fixture.result.types.snapshot())
        .expect("restore type snapshot");
    assert!(restored.space_mapping(f).is_none());
    super::typecheck::space::reconstruct_space_domains_from_hir(
        fixture.result.hir.as_ref().unwrap(),
        &mut restored,
        &fixture.result.resolver,
    );
    let mut arena = radix_types::space_expr::SpaceExprArena::default();
    for (id, expected) in [(f, 4_u128), (g, 16)] {
        let Some(radix_types::space_expr::SpaceMemberCount::Exact(count)) =
            radix_types::space_mapping::member_count(
                &SpaceRef::Named(id),
                &mut restored,
                &mut arena,
            )
            .unwrap()
        else {
            panic!("exact count")
        };
        assert_eq!(
            arena.materialize(count, 128),
            Some(radix_types::space_count::SpaceCount::from(expected))
        );
    }
}

#[test]
fn cyclic_mapping_metadata_is_rejected_when_counted() {
    let mut types = radix_types::TypeTable::new();
    let id = DefId(9001);
    types.register_space_mapping(
        id,
        radix_types::space::SpaceMappingSpec {
            type_param_names: vec![],
            domain: SpaceRef::Named(id),
            codomain: SpaceRef::Named(id),
            alias: None,
        },
    );
    let mut arena = radix_types::space_expr::SpaceExprArena::default();
    assert_eq!(
        radix_types::space_mapping::member_count(&SpaceRef::Named(id), &mut types, &mut arena),
        Err(radix_types::space_mapping::MappingCountError::Recursion)
    );
}

#[test]
fn space_witness_and_point_param_specialize_and_combine_with_size_witness() {
    let fixture = analyze_ok_la(
        r#"
spatium Team { axis insignatus id ∈ ante 2 }
spatium Other { axis insignatus id ∈ ante 2 }
spatium WorkerA<spatium T, magnitudo MaxSlots>(punctum<T> team) {
    axis insignatus slot ∈ ante MaxSlots
}
spatium WorkerB<punctum P, magnitudo MaxSlots>(P team) {
    axis insignatus slot ∈ ante MaxSlots
}
spatium Pair<spatium T, punctum P, magnitudo N>(punctum<T> first, P second) {
    axis insignatus slot ∈ ante N
}
spatium Wrap<spatium S, punctum Q>(punctum<S> first, Q second) = Pair<S, Q, magnitudo 4>
spatium WrapPointOfS<spatium S>(punctum<S> first) = Pair<S, punctum<S>, magnitudo 4>
spatium StaffA = WorkerA<Team, magnitudo 8>
spatium StaffB = WorkerB<punctum<Team>, magnitudo 8>
spatium MixedPair = Pair<Team, punctum<Other>, magnitudo 4>
functio add<fractus F>(F a, F b) → F { redde a + b }
functio use(
    punctum<Team> team,
    punctum<WorkerA<Team, magnitudo 8>(team)> wa,
    punctum<WorkerB<punctum<Team>, magnitudo 8>(team)> wb
) → vacuum {}
"#,
    );
    let hir = fixture.result.hir.as_ref().expect("hir");
    let mut types = fixture.result.types.clone();

    let find_space = |name: &str| {
        hir.items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Space(space) if fixture.interner.resolve(space.name) == name => {
                    Some(space)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing space {name}"))
    };

    let team_def = fixture
        .result
        .resolver
        .lookup(fixture.interner.lookup("Team").unwrap())
        .unwrap();
    let other_def = fixture
        .result
        .resolver
        .lookup(fixture.interner.lookup("Other").unwrap())
        .unwrap();
    let worker_a = find_space("WorkerA");
    let worker_b = find_space("WorkerB");
    let pair = find_space("Pair");

    assert_eq!(
        worker_a.witness_kinds,
        vec![Some(radix_syntax::SpaceParamKind::Space), None]
    );
    assert_eq!(
        worker_b.witness_kinds,
        vec![Some(radix_syntax::SpaceParamKind::Point), None]
    );
    assert_eq!(
        pair.witness_kinds,
        vec![
            Some(radix_syntax::SpaceParamKind::Space),
            Some(radix_syntax::SpaceParamKind::Point),
            None,
        ]
    );

    // Unspecialized independent `space T` and `point P` parameters have no invented tie.
    let pair_a_ty = pair.value_params[0].ty;
    let pair_b_ty = pair.value_params[1].ty;
    assert!(!types.equals(pair_a_ty, pair_b_ty));
    assert!(!types.is_assignable(pair_a_ty, pair_b_ty));
    assert!(!types.is_assignable(pair_b_ty, pair_a_ty));

    // Substituting `T -> Team` and `P -> point<Team>` yields the exact same argument type.
    let team_point = types.point(SpaceRef::Named(team_def));
    let mut a_spaces = handroll::FxHashMap::default();
    a_spaces.insert(worker_a.type_params[0].def_id, SpaceRef::Named(team_def));
    let mut b_points = handroll::FxHashMap::default();
    b_points.insert(worker_b.type_params[0].name, team_point);
    let empty_spaces = handroll::FxHashMap::default();
    let empty_points = handroll::FxHashMap::default();

    let arg_a =
        types.substitute_space_family_type(worker_a.value_params[0].ty, &a_spaces, &empty_points);
    let arg_b =
        types.substitute_space_family_type(worker_b.value_params[0].ty, &empty_spaces, &b_points);
    assert!(types.equals(arg_a, arg_b));
    assert!(types.equals(arg_a, team_point));

    // Independent specialization preserves `Team` vs `Other`.
    let other_point = types.point(SpaceRef::Named(other_def));
    let mut pair_spaces = handroll::FxHashMap::default();
    pair_spaces.insert(pair.type_params[0].def_id, SpaceRef::Named(team_def));
    let mut pair_points = handroll::FxHashMap::default();
    pair_points.insert(pair.type_params[1].name, other_point);
    let sub_first = types.substitute_space_family_type(pair_a_ty, &pair_spaces, &pair_points);
    let sub_second = types.substitute_space_family_type(pair_b_ty, &pair_spaces, &pair_points);
    assert!(types.equals(sub_first, team_point));
    assert!(types.equals(sub_second, other_point));
    assert!(!types.equals(sub_first, sub_second));

    // Confirm numeric generic parameter `add<float F>` remains preserved.
    assert!(hir.items.iter().any(|item| matches!(
        &item.kind,
        HirItemKind::Function(func)
            if fixture.interner.resolve(func.name) == "add"
                && func.type_params.len() == 1
                && func.type_params[0].constraint == radix_hir::HirTypeParamConstraint::Float
    )));
}

#[test]
fn rejects_swapped_space_and_point_witness_kinds_and_value_in_type_slot() {
    let cases = [
        (
            "point_in_space_slot",
            r#"
spatium Team { axis insignatus id ∈ ante 2 }
spatium WorkerA<spatium T, magnitudo N>(punctum<T> team) { axis insignatus slot ∈ ante N }
spatium Bad = WorkerA<punctum<Team>, magnitudo 8>
"#,
            DiagnosticId::GenericArgumentKindMismatch,
        ),
        (
            "space_in_point_slot",
            r#"
spatium Team { axis insignatus id ∈ ante 2 }
spatium WorkerB<punctum P, magnitudo N>(P team) { axis insignatus slot ∈ ante N }
spatium Bad = WorkerB<Team, magnitudo 8>
"#,
            DiagnosticId::GenericArgumentKindMismatch,
        ),
        (
            "non_space_type_in_space_slot",
            r#"
spatium WorkerA<spatium T, magnitudo N>(punctum<T> team) { axis insignatus slot ∈ ante N }
spatium Bad = WorkerA<insignatus, magnitudo 8>
"#,
            DiagnosticId::GenericArgumentKindMismatch,
        ),
        (
            "non_point_type_in_point_slot",
            r#"
spatium WorkerB<punctum P, magnitudo N>(P team) { axis insignatus slot ∈ ante N }
spatium Bad = WorkerB<insignatus, magnitudo 8>
"#,
            DiagnosticId::GenericArgumentKindMismatch,
        ),
        (
            "size_in_space_slot",
            r#"
spatium WorkerA<spatium T, magnitudo N>(punctum<T> team) { axis insignatus slot ∈ ante N }
spatium Bad = WorkerA<magnitudo 8, magnitudo 8>
"#,
            DiagnosticId::GenericArgumentKindMismatch,
        ),
        (
            "space_in_size_slot",
            r#"
spatium Team { axis insignatus id ∈ ante 2 }
spatium WorkerA<spatium T, magnitudo N>(punctum<T> team) { axis insignatus slot ∈ ante N }
spatium Bad = WorkerA<Team, Team>
"#,
            DiagnosticId::GenericArgumentKindMismatch,
        ),
        (
            "swapped_generic_params_in_forwarding_space",
            r#"
spatium Pair<spatium T, punctum P>(punctum<T> a, P b) { axis insignatus slot ∈ ante 2 }
spatium Bad<spatium S, punctum Q>(punctum<S> a, Q b) = Pair<Q, S>
"#,
            DiagnosticId::GenericArgumentKindMismatch,
        ),
        (
            "point_value_in_point_type_slot",
            r#"
spatium Team { axis insignatus id ∈ ante 2 }
spatium WorkerB<punctum P, magnitudo N>(P team) { axis insignatus slot ∈ ante N }
functio use(punctum<Team> t, punctum<WorkerB<t, magnitudo 8>(t)> w) → vacuum {}
"#,
            DiagnosticId::GenericArgumentKindMismatch,
        ),
        (
            "point_value_in_space_witness_slot",
            r#"
spatium Team { axis insignatus id ∈ ante 2 }
spatium WorkerA<spatium T, magnitudo N>(punctum<T> team) { axis insignatus slot ∈ ante N }
functio use(punctum<Team> t, punctum<WorkerA<t, magnitudo 8>(t)> w) → vacuum {}
"#,
            DiagnosticId::GenericArgumentKindMismatch,
        ),
        (
            "point_param_used_as_space_in_point",
            r#"
spatium Bad<punctum P>(punctum<P> team) { axis insignatus slot ∈ ante 2 }
"#,
            DiagnosticId::SpaceNameNotSpace,
        ),
        (
            "space_witness_used_as_value_type",
            r#"
spatium Bad<spatium T>(T team) { axis insignatus slot ∈ ante 2 }
"#,
            DiagnosticId::SpaceRequiresPointType,
        ),
    ];

    for (label, source, expected) in cases {
        let fixture = analyze_source_la(source);
        assert!(
            fixture
                .result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(expected)),
            "{label}: expected {expected:?}, got {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn point_type_alias_checked_after_alias_lowering() {
    let valid = analyze_ok_la(
        r#"
spatium Team { axis insignatus id ∈ ante 2 }
typus TeamPoint = punctum<Team>
spatium WorkerB<punctum P, magnitudo N>(P team) { axis insignatus slot ∈ ante N }
spatium Staff = WorkerB<TeamPoint, magnitudo 8>
"#,
    );
    assert!(
        valid.result.diagnostics.is_empty(),
        "{:?}",
        valid.result.diagnostics
    );

    let invalid = analyze_source_la(
        r#"
typus NotAPoint = insignatus
spatium WorkerB<punctum P, magnitudo N>(P team) { axis insignatus slot ∈ ante N }
spatium Staff = WorkerB<NotAPoint, magnitudo 8>
"#,
    );
    expect_diagnostic(&invalid, DiagnosticId::GenericArgumentKindMismatch);
}

#[test]
fn compact_field_view_conversion_accepts_valid_and_rejects_invalid_shapes_and_layouts() {
    let ok = analyze_ok_la(
        r#"
spatium Operarius { axis u32 id ∈ [10, 20, 30] sine id ≡ 20 }
spatium Vacuus { axis u32 id ∈ [1, 2] sine id ≻ 0 }
functio valida(tensor<f32, [2]> buf, tensor<f32, [0]> empty_buf) → bivalens {
    fac {
        sit ager<Operarius, f32> f1 ← buf ↦ ager<Operarius, f32>
        sit ager<Operarius, f32, via compact> f2 ← buf ↦ ager<Operarius, f32, via compact>
        sit ager<Vacuus, f32> ef ← empty_buf ↦ ager<Vacuus, f32>
        redde verum
    } cape err {
        redde falsum
    }
}
"#,
    );
    assert!(ok.result.success());

    let masked = analyze_source_la(
        r#"
spatium Operarius { axis u32 id ∈ [10, 20, 30] }
functio f(tensor<f32, [3]> buf) {
    fac { sit ager<Operarius, f32, via masked> x ← buf ↦ ager<Operarius, f32, via masked> } cape err {}
}
"#,
    );
    expect_diagnostic(&masked, DiagnosticId::FieldOperationNotImplemented);

    let bad_elem = analyze_source_la(
        r#"
spatium Operarius { axis u32 id ∈ [10, 20, 30] }
functio f(tensor<i64, [3]> buf) {
    fac { sit ager<Operarius, f32> x ← buf ↦ ager<Operarius, f32> } cape err {}
}
"#,
    );
    expect_diagnostic(&bad_elem, DiagnosticId::FieldElementUnsupported);

    let bad_rank = analyze_source_la(
        r#"
spatium Operarius { axis u32 id ∈ [10, 20, 30, 40] }
functio f(tensor<f32, [2, 2]> buf) {
    fac { sit ager<Operarius, f32> x ← buf ↦ ager<Operarius, f32> } cape err {}
}
"#,
    );
    expect_diagnostic(&bad_rank, DiagnosticId::FieldLayoutInvalid);

    let bad_len = analyze_source_la(
        r#"
spatium Operarius { axis u32 id ∈ [10, 20, 30] }
functio f(tensor<f32, [2]> buf) {
    fac { sit ager<Operarius, f32> x ← buf ↦ ager<Operarius, f32> } cape err {}
}
"#,
    );
    expect_diagnostic(&bad_len, DiagnosticId::FieldLayoutInvalid);

    let non_tensor = analyze_source_la(
        r#"
spatium Operarius { axis u32 id ∈ [10, 20, 30] }
functio f(lista<f32> buf) {
    fac { sit ager<Operarius, f32> x ← buf ↦ ager<Operarius, f32> } cape err {}
}
"#,
    );
    expect_diagnostic(&non_tensor, DiagnosticId::UnsupportedConversion);

    let unhandled = analyze_source_la(
        r#"
spatium Operarius { axis u32 id ∈ [10, 20, 30] }
functio f(tensor<f32, [3]> buf) {
    sit ager<Operarius, f32> x ← buf ↦ ager<Operarius, f32>
}
"#,
    );
    expect_diagnostic(&unhandled, DiagnosticId::FailableConversionRequiresHandler);
}

#[test]
fn masked_field_observation_bridge_accepts_valid_and_rejects_invalid_shapes() {
    let ok = analyze_ok_la(
        r#"
spatium Grid {
    axis magnitudo x ∈ [2, 4, 8]
    axis magnitudo y ∈ [1, 3, 4]
    sine x ≡ 4 et y ≡ 3
}
functio roundtrip(ratio<values: tensor<insignatus, [3, 3]>, valid: tensor<bivalens, [3, 3]>> obs) → ratio<values: tensor<insignatus, [3, 3]>, valid: tensor<bivalens, [3, 3]>> {
    fac {
        sit ager<Grid, insignatus, via masked> mf ← obs ↦ ager<Grid, insignatus, via masked>
        redde mf ↦ ratio<values: tensor<insignatus, [3, 3]>, valid: tensor<bivalens, [3, 3]>>
    } cape err {
        redde obs
    }
}
"#,
    );
    assert!(ok.result.success());

    // Wrong axis order/shape ([2, 3] vs [3, 2] with equal capacity 6).
    let wrong_shape = analyze_source_la(
        r#"
spatium Rect {
    axis magnitudo r ∈ ante 3
    axis magnitudo c ∈ ante 2
}
functio f(ratio<values: tensor<insignatus, [2, 3]>, valid: tensor<bivalens, [2, 3]>> obs) {
    fac { sit ager<Rect, insignatus, via masked> x ← obs ↦ ager<Rect, insignatus, via masked> } cape err {}
}
"#,
    );
    expect_diagnostic(&wrong_shape, DiagnosticId::FieldLayoutInvalid);

    // Unpadded 1-D input for 2-D rectangular domain.
    let unpadded = analyze_source_la(
        r#"
spatium Rect {
    axis magnitudo r ∈ ante 3
    axis magnitudo c ∈ ante 2
}
functio f(ratio<values: tensor<insignatus, [5]>, valid: tensor<bivalens, [5]>> obs) {
    fac { sit ager<Rect, insignatus, via masked> x ← obs ↦ ager<Rect, insignatus, via masked> } cape err {}
}
"#,
    );
    expect_diagnostic(&unpadded, DiagnosticId::FieldLayoutInvalid);

    // Wrong valid mask element type (u8 instead of bool).
    let bad_mask_ty = analyze_source_la(
        r#"
spatium Grid { axis magnitudo x ∈ ante 3 }
functio f(ratio<values: tensor<insignatus, [3]>, valid: tensor<u8, [3]>> obs) {
    fac { sit ager<Grid, insignatus, via masked> x ← obs ↦ ager<Grid, insignatus, via masked> } cape err {}
}
"#,
    );
    expect_diagnostic(&bad_mask_ty, DiagnosticId::FieldLayoutInvalid);

    // Wrong values element type (f64 instead of i64).
    let bad_val_ty = analyze_source_la(
        r#"
spatium Grid { axis magnitudo x ∈ ante 3 }
functio f(ratio<values: tensor<f64, [3]>, valid: tensor<bivalens, [3]>> obs) {
    fac { sit ager<Grid, insignatus, via masked> x ← obs ↦ ager<Grid, insignatus, via masked> } cape err {}
}
"#,
    );
    expect_diagnostic(&bad_val_ty, DiagnosticId::FieldElementUnsupported);

    // Unhandled failable conversion without catch or error channel.
    let unhandled = analyze_source_la(
        r#"
spatium Grid { axis magnitudo x ∈ ante 3 }
functio f(ratio<values: tensor<insignatus, [3]>, valid: tensor<bivalens, [3]>> obs) {
    sit ager<Grid, insignatus, via masked> x ← obs ↦ ager<Grid, insignatus, via masked>
}
"#,
    );
    expect_diagnostic(&unhandled, DiagnosticId::FailableConversionRequiresHandler);

    // Missing required record field (`valid`).
    let missing_field = analyze_source_la(
        r#"
spatium Grid { axis magnitudo x ∈ ante 3 }
functio f(ratio<values: tensor<insignatus, [3]>> obs) {
    fac { sit ager<Grid, insignatus, via masked> x ← obs ↦ ager<Grid, insignatus, via masked> } cape err {}
}
"#,
    );
    expect_diagnostic(&missing_field, DiagnosticId::FieldLayoutInvalid);
}

#[test]
fn compact_mapping_point_field_preserves_domain_identity_and_carrier_rules() {
    let ok = analyze_ok_la(
        r#"
spatium Cell { axis u32 i ∈ ante 8 }
spatium Bit { axis u32 b ∈ ante 2 }
spatium Nbhd { axis u32 n ∈ ante 8 }
spatium Tri { axis u32 t ∈ ante 3 }
spatium Nine { axis u32 n ∈ ante 9 }
spatium Board = Cell → Bit
spatium Rule = Nbhd → Bit
spatium TriMap = Tri → Tri
spatium BigMap = Nine → Bit
spatium Patch { axis u32 s ∈ ante 2 }
functio valida(
    varia tensor<u8, [2]> boards_buf,
    tensor<u8, [2]> rules_buf,
    tensor<u8, [2]> tris_buf,
    tensor<u32, [2]> big_buf,
    punctum<Patch> p,
    punctum<Board> b
) → bivalens {
    fac {
        varia ager<Patch, punctum<Board>> boards ← boards_buf ↦ ager<Patch, punctum<Board>>
        sit ager<Patch, punctum<Rule>> rules ← rules_buf ↦ ager<Patch, punctum<Rule>>
        sit ager<Patch, punctum<TriMap>> tris ← tris_buf ↦ ager<Patch, punctum<TriMap>>
        sit ager<Patch, punctum<BigMap>> bigs ← big_buf ↦ ager<Patch, punctum<BigMap>>
        boards[p] ← b
        sit punctum<Board> read_b ← boards[p]
        sit punctum<Rule> read_r ← rules[p]
        sit punctum<TriMap> read_t ← tris[p]
        sit punctum<BigMap> read_big ← bigs[p]
        redde verum
    } cape err {
        redde falsum
    }
}
"#,
    );
    assert!(ok.result.success());

    // Mismatched board vs rule domain type on write must be rejected.
    let mismatch_write = analyze_source_la(
        r#"
spatium Cell { axis u32 i ∈ ante 8 }
spatium Bit { axis u32 b ∈ ante 2 }
spatium Nbhd { axis u32 n ∈ ante 8 }
spatium Board = Cell → Bit
spatium Rule = Nbhd → Bit
spatium Patch { axis u32 s ∈ ante 2 }
functio f(varia ager<Patch, punctum<Board>> boards, punctum<Patch> p, punctum<Rule> r) {
    boards[p] ← r
}
"#,
    );
    assert!(
        !mismatch_write.result.success(),
        "writing point<Rule> into field<Patch, point<Board>> must fail typecheck"
    );

    // Wrong carrier width (u32 for 256-member Board, u8 for 512-member BigMap, u16, b8, i64).
    let wrong_carriers = [
        ("u32_for_board", "tensor<u32, [2]>", "Board"),
        ("i64_for_board", "tensor<i64, [2]>", "Board"),
        ("u16_for_big", "tensor<u16, [2]>", "BigMap"),
        ("u8_for_big", "tensor<u8, [2]>", "BigMap"),
        ("b8_for_board", "tensor<b8, [2]>", "Board"),
    ];
    for (label, tensor_ty, elem_space) in wrong_carriers {
        let src = format!(
            r#"
spatium Cell {{ axis u32 i ∈ ante 8 }}
spatium Bit {{ axis u32 b ∈ ante 2 }}
spatium Nine {{ axis u32 n ∈ ante 9 }}
spatium Board = Cell → Bit
spatium BigMap = Nine → Bit
spatium Patch {{ axis u32 s ∈ ante 2 }}
functio f({tensor_ty} buf) {{
    fac {{ sit ager<Patch, punctum<{elem_space}>> x ← buf ↦ ager<Patch, punctum<{elem_space}>> }} cape err {{}}
}}
"#
        );
        let parsed = analyze_source_la(&src);
        expect_diagnostic(&parsed, DiagnosticId::FieldElementUnsupported);
        let _ = label;
    }

    // Masked mapping-point field stays refused (#4443).
    let masked = analyze_source_la(
        r#"
spatium Cell { axis u32 i ∈ ante 8 }
spatium Bit { axis u32 b ∈ ante 2 }
spatium Board = Cell → Bit
spatium Patch { axis u32 s ∈ ante 2 }
functio f(tensor<u8, [2]> buf) {
    fac {
        sit ager<Patch, punctum<Board>, via masked> x ← buf ↦ ager<Patch, punctum<Board>, via masked>
    } cape err {}
}
"#,
    );
    expect_diagnostic(&masked, DiagnosticId::FieldOperationNotImplemented);

    // Oversized mapping (> 2^64) stays refused.
    let oversized = analyze_source_la(
        r#"
spatium Big { axis u32 i ∈ ante 65 }
spatium Bit { axis u32 b ∈ ante 2 }
spatium Huge = Big → Bit
spatium Patch { axis u32 s ∈ ante 2 }
functio f(tensor<u64, [2]> buf) {
    fac { sit ager<Patch, punctum<Huge>> x ← buf ↦ ager<Patch, punctum<Huge>> } cape err {}
}
"#,
    );
    expect_diagnostic(&oversized, DiagnosticId::FieldElementUnsupported);
}
