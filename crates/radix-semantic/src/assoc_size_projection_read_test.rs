use crate::{
    Resolver, TypeTable, locale,
    passes::{collect, resolve},
};
use radix_diagnostics::DiagnosticId;

fn resolve_source(source: &str, language: &str) -> Vec<crate::SemanticError> {
    let pack =
        locale::LocalePack::from_toml_path(locale::workspace_locale_pack_path(language)).unwrap();
    let parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse: {:?}", parsed.errors);
    let program = parsed.program.unwrap();
    let mut resolver = Resolver::new();
    let mut types = TypeTable::new();
    collect::collect(&program, &mut resolver, &mut types).expect("collect");
    resolve::resolve(&program, &mut resolver, &parsed.interner, &mut types)
        .err()
        .unwrap_or_default()
}

#[test]
fn assoc_size_projection_bare_reads_and_controls() {
    for (language, source) in [
        (
            "en",
            "interface A { const size D }\nfn f<M implements A>() → signed { return M.D }",
        ),
        (
            "en",
            "interface A {} interface B { const size D }\nfn f<M implements A ∩ B>() → signed { return M.D }",
        ),
        (
            "la",
            "implendum A { fixum magnitudo D }\nfunctio f<M implet A>() → signatus { redde M.D }",
        ),
    ] {
        let errors = resolve_source(source, language);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!(errors[0].diagnostic_id, Some(DiagnosticId::NameNotValue));
        assert_eq!(
            &source[errors[0].span.start as usize..errors[0].span.end as usize],
            "M.D"
        );
    }
    for source in [
        "class Box { const size N = 4 } fn f() → signed { return Box.N }",
        "class Box { let signed D } fn f(Box M) → signed { return M.D }",
        "fn f<signed M>(M x) → M { return M.MAX }",
        "interface A { const size D } fn f<M implements A>() → signed { return M.OTHER }",
        "interface A { const size D } fn f<M implements A>() { M.D() }",
        "interface A { const size D } fn f<M implements A>(tensor<f32, [M.D]> x) {}",
        "interface A { const size D } fn consume<size N>() {} fn f<M implements A>() { consume<size M.D>() }",
        "interface A { const size D } fn f<M implements A>() { let signed M ← 1\n print M.D }",
    ] {
        let errors = resolve_source(source, "en");
        assert!(errors.is_empty(), "{source}: {errors:?}");
    }
    assoc_size_projection_qualified_type_control();
}

fn assoc_size_projection_qualified_type_control() {
    use crate::file_interface::{FileExport, FileExportKind, FileInterface, InterfaceStructExport};
    use crate::passes::visibility_annotation::VisibilityTier;
    use std::collections::BTreeMap;
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "D".into(),
        kind: FileExportKind::Struct(InterfaceStructExport {
            name: "D".into(),
            is_json: false,
            implements: vec![],
            params: vec![],
            fields: vec![],
            methods: vec![],
            annotation_contract: None,
        }),
    });
    let fixture = crate::test_support::analyze_source_with_import_contract_la(
        "importa ex \"./lib\" M\nfunctio consume<T>() {} functio f() { consume<M.D>() }",
        BTreeMap::from([(
            "M".into(),
            BTreeMap::from([("D".into(), VisibilityTier::Public)]),
        )]),
        BTreeMap::from([("M".into(), interface)]),
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
}

#[test]
fn assoc_size_projection_marked_reads() {
    use radix_hir::visit::{HirVisitor, walk_expr};
    use radix_hir::{HirExpression, HirExpressionKind};
    let source = "implendum A { fixum magnitudo D } functio f<M implet A>() → signatus { redde magnitudo M.D + 1 }";
    let fixture = crate::test_support::analyze_source_la(source);
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
    struct Paths {
        paths: Vec<(radix_hir::DefId, Option<crate::TypeId>)>,
        params: Vec<radix_hir::DefId>,
        binary_lhs: Vec<radix_hir::DefId>,
    }
    impl HirVisitor for Paths {
        fn visit_expr(&mut self, e: &HirExpression) {
            if let HirExpressionKind::Path(id) = e.kind {
                self.paths.push((id, e.ty));
            }
            if let HirExpressionKind::Binary(_, lhs, _) = &e.kind
                && let HirExpressionKind::Path(id) = lhs.kind
            {
                self.binary_lhs.push(id);
            }
            walk_expr(self, e);
        }
        fn visit_function(&mut self, f: &radix_hir::HirFunction) {
            self.params.extend(f.type_params.iter().map(|p| p.def_id));
            radix_hir::visit::walk_function(self, f);
        }
    }
    let mut paths = Paths {
        paths: vec![],
        params: vec![],
        binary_lhs: vec![],
    };
    paths.visit_program(fixture.hir.as_ref().unwrap());
    let (path, ty, base, index) = paths
        .paths
        .iter()
        .find_map(|(id, ty)| {
            fixture
                .types
                .assoc_size_value_indices
                .get(id)
                .map(|(base, index)| (*id, *ty, *base, *index))
        })
        .unwrap();
    assert!(paths.params.contains(&base));
    assert!(paths.binary_lhs.contains(&path));
    assert_eq!(ty, Some(fixture.types.primitive(crate::Primitive::Int)));
    let encoded = serde_json::to_string(&fixture.types.snapshot()).unwrap();
    let snapshot = serde_json::from_str(&encoded).unwrap();
    let restored = TypeTable::from_snapshot(snapshot).unwrap();
    assert_eq!(
        restored.assoc_size_value_indices.get(&path),
        Some(&(base, index))
    );
    let crate::IndexExpr::Param(symbol) = restored.get_index(index) else {
        panic!()
    };
    assert_eq!(
        radix_types::parse_assoc_size(fixture.interner.resolve(*symbol)),
        Some(("M", "D"))
    );
    let snapshot = fixture.types.snapshot();
    let wire = radix_hir_fhir::sexp::encode_type_table_snapshot(&snapshot, &fixture.interner)
        .expect("portable type table encodes")
        .to_string_compact();
    let mut destination = radix_lexer::Interner::new();
    destination.intern_raw("unrelated");
    let decoded = radix_sexp::sexp::parse(&wire).expect("portable type table parses");
    let portable = radix_hir_fhir::sexp::decode_type_table(&decoded, &mut destination)
        .expect("portable type table decodes");
    assert_eq!(
        portable.assoc_size_value_indices.get(&path),
        Some(&(base, index))
    );
    let crate::IndexExpr::Param(symbol) = portable.get_index(index) else {
        panic!("portable projection must remain symbolic");
    };
    assert_eq!(
        radix_types::parse_assoc_size(destination.resolve(*symbol)),
        Some(("M", "D"))
    );
    let encoded = serde_json::to_value(&snapshot).expect("snapshot serializes");
    let decoded = serde_json::from_value(encoded.clone()).expect("snapshot deserializes");
    let restored = TypeTable::from_snapshot(decoded).expect("snapshot restores");
    assert_eq!(
        restored.assoc_size_value_indices,
        fixture.types.assoc_size_value_indices
    );
    let bytes = postcard::to_allocvec(&snapshot).expect("snapshot encodes");
    let decoded = postcard::from_bytes(&bytes).expect("snapshot decodes");
    let restored = TypeTable::from_snapshot(decoded).expect("snapshot restores");
    assert_eq!(
        restored.assoc_size_value_indices,
        fixture.types.assoc_size_value_indices
    );
    let mut legacy = encoded.clone();
    legacy
        .as_object_mut()
        .unwrap()
        .remove("assoc_size_value_indices");
    let decoded = serde_json::from_value(legacy).expect("legacy snapshot deserializes");
    assert!(
        TypeTable::from_snapshot(decoded)
            .unwrap()
            .assoc_size_value_indices
            .is_empty()
    );
    let mut invalid = encoded;
    let entries = invalid["assoc_size_value_indices"].as_array_mut().unwrap();
    entries[0][2] = serde_json::json!(u32::MAX);
    let decoded = serde_json::from_value(invalid).expect("invalid snapshot deserializes");
    assert!(TypeTable::from_snapshot(decoded).is_err());
    assoc_size_projection_bare_reads_and_controls();
    for (source, diagnostic) in [
        (
            "functio f<M>() → signatus { redde magnitudo M.D }",
            DiagnosticId::AssocSizeParamUnbounded,
        ),
        (
            "implendum A {} functio f<M implet A>() → signatus { redde magnitudo M.D }",
            DiagnosticId::AssocSizeMemberUnknown,
        ),
    ] {
        let errors = resolve_source(source, "la");
        assert!(
            errors.iter().any(|e| e.diagnostic_id == Some(diagnostic)),
            "{errors:?}"
        );
    }
}
