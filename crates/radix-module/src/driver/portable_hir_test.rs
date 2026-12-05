//! Portable section retention and forced-source driver regressions.

use super::{AnalyzeRequest, Config, Session, SexpIrKind, analyze_source_forced, peel_raw_source};
use crate::diagnostics::DiagnosticId;

#[cfg(feature = "hir-fhir")]
use crate::hir::visit::{HirVisitorMut, walk_expr_mut};

#[test]
fn portable_hir_peeling_retains_payload_stamp_and_program_identity() {
    let plain = peel_raw_source("plain.fab", "main {}\n").expect("source-only document");
    assert!(plain.has_program);
    assert!(plain.ir.is_empty());
    let digest = "a".repeat(64);
    let raw = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {{}}\n\n+++ faber test\ntest \"t\" {{}}\n\n+++ sexp hir sha256:{digest}\n(artifact)\n"
    );
    let peeled = peel_raw_source("dual.fab", &raw).unwrap();
    assert!(peeled.has_program);
    assert_eq!(peeled.body, "main {}\n");
    assert!(peeled.test.is_some());
    assert_eq!(peeled.ir.len(), 1);
    let section = peeled.ir[0];
    assert_eq!(section.kind, SexpIrKind::Hir);
    assert_eq!(section.digest, Some(digest.as_str()));
    assert_eq!(section.content, "(artifact)\n");
    assert_eq!(&raw[section.byte_offset as usize..], section.content);

    let raw = "+++ faber test\ntest \"t\" {}\n\n+++ sexp hir\n(artifact)\n";
    let peeled = peel_raw_source("test-and-ir.fab", raw).unwrap();
    assert!(!peeled.has_program, "test code is not the program body");
    assert!(peeled.test.is_some());
    assert_eq!(peeled.ir[0].digest, None);
}

#[test]
fn portable_hir_forced_source_accepts_empty_marker_free_programs() {
    let session = Session::new(Config::default());
    for source in ["", " \t\n\r\n", "#!/usr/bin/env fsh\n", "#!/usr/bin/env fsh\n  \n"] {
        let peeled = peel_raw_source("empty.fab", source).expect("marker-free source");
        assert!(peeled.has_program, "marker-free input is a program: {source:?}");
        let ordinary = super::analyze_source(&session, "empty.fab", source, AnalyzeRequest::default())
            .expect("ordinary analysis accepts empty source");
        let forced = analyze_source_forced(&session, "empty.fab", source, AnalyzeRequest::default())
            .expect("forced analysis accepts the same source");
        assert_eq!(forced.hir, ordinary.hir);
    }

    for source in [
        "  \n+++ sexp hir\n(artifact)\n",
        "#!/usr/bin/env fsh\n\n+++ faber test\ntest \"t\" {}\n",
    ] {
        assert!(!peel_raw_source("section.fab", source).unwrap().has_program);
        let diagnostics = analyze_source_forced(&session, "section.fab", source, AnalyzeRequest::default())
            .err()
            .expect("sections without a program must not be forced as source");
        assert!(
            diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::MissingFaberSection))
        );
    }
}

#[test]
fn portable_hir_forced_source_ignores_the_cache_but_requires_a_program() {
    let session = Session::new(Config::default());
    let source = "+++ faber\nmain {}\n\n+++ sexp hir\n(this is not HIR)\n";
    analyze_source_forced(&session, "dual.fab", source, AnalyzeRequest::default())
        .expect("forced source must not decode the invalid cache");

    for source in [
        "+++ sexp hir\n(artifact)\n",
        "+++ faber test\ntest \"t\" {}\n",
        "+++ faber test\ntest \"t\" {}\n\n+++ sexp hir\n(artifact)\n",
    ] {
        let diagnostics = analyze_source_forced(&session, "ir.fab", source, AnalyzeRequest::default())
            .err()
            .expect("IR or tests alone are not authored source");
        assert!(
            diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::MissingFaberSection))
        );
    }
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_loader_rejects_untyped_root_and_provider_expressions() {
    use crate::hir::{HirExpression, HirExpressionKind};
    use radix_hir_fhir::{HirArtifactError, ProviderCarriageEntryWire};
    use std::path::Path;

    struct CorruptLiteral(bool);
    impl HirVisitorMut for CorruptLiteral {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if !self.0 && matches!(expr.kind, HirExpressionKind::Literal(_)) {
                self.0 = true;
                expr.ty = None;
            }
            walk_expr_mut(self, expr);
        }
    }

    let session = Session::new(Config::default());
    let mut root = super::analyze_source(&session, "root.fab", "main { print 1.0 }\n", AnalyzeRequest::default())
        .expect("root analyzes");
    let provider = crate::program::provider_unit_for_target(
        &session,
        Path::new("provider.fab"),
        "fn value() → float { return 1.0 }\n",
    );
    assert!(provider.lock_unit().is_some(), "provider analyzes");
    root.provider_units.insert("./provider", provider);
    let mut artifact = crate::hir::serialize::from_analyzed(&root, "test", "root.fab");
    let Some(ProviderCarriageEntryWire::Unit(provider)) = artifact.provider_units.get_mut("./provider") else {
        panic!("carried provider missing")
    };
    // Reuse a genuinely analyzed provider to exercise a nested provider's own arena.
    let nested = provider.clone();
    provider
        .nested
        .insert("./nested".to_owned(), ProviderCarriageEntryWire::Unit(nested));
    let encode = |value: &radix_hir_fhir::HirArtifact| radix_hir_fhir::encode_sexp(value).expect("encode");
    crate::hir::artifact::load_fhir_sexp(&encode(&artifact)).expect("valid analyzed unit loads");

    for location in ["root", "provider", "nested"] {
        let mut invalid = artifact.clone();
        let hir = if location != "root" {
            let Some(ProviderCarriageEntryWire::Unit(unit)) = invalid.provider_units.get_mut("./provider") else {
                panic!("carried provider missing")
            };
            if location == "nested" {
                let Some(ProviderCarriageEntryWire::Unit(nested)) = unit.nested.get_mut("./nested") else {
                    panic!("nested provider missing")
                };
                &mut nested.hir
            } else {
                &mut unit.hir
            }
        } else {
            &mut invalid.hir
        };
        let mut corrupt = CorruptLiteral(false);
        corrupt.visit_program_mut(hir);
        assert!(corrupt.0, "fixture must contain a literal");
        let text = encode(&invalid);
        radix_hir_fhir::decode_sexp(&text).expect("codec permits missing expression types");
        let error = crate::hir::artifact::load_fhir_sexp(&text)
            .err()
            .expect("loader must refuse incomplete expressions");
        assert!(matches!(error, HirArtifactError::MalformedSnapshot { kind: "HIR", .. }));
    }
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_loader_accepts_analyzed_field_default() {
    let session = Session::new(Config::default().with_latin_locale());
    let source = "genus G {\n    varia numerus a = 1\n}\nincipit { nota \"ok\" }\n";
    let unit = super::analyze_source(&session, "default.fab", source, AnalyzeRequest::default())
        .expect("field default analyzes");
    let artifact = crate::hir::serialize::from_analyzed(&unit, "test", "default.fab");
    let text = radix_hir_fhir::encode_sexp(&artifact).expect("field default encodes");
    crate::hir::artifact::load_fhir_sexp(&text).expect("valid field default must load");
}

#[test]
fn portable_hir_forced_source_keeps_locale_edition_and_import_contract() {
    use crate::diagnostics::Edition;
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceConstValue, InterfaceTypeSnapshot,
    };
    use crate::semantic::Primitive;
    use crate::semantic::passes::visibility_annotation::VisibilityTier;
    use std::collections::BTreeMap;

    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "BASE".to_owned(),
        kind: FileExportKind::Const(
            InterfaceTypeSnapshot::Primitive(Primitive::Int),
            Some(InterfaceConstValue::Int(5)),
        ),
    });
    let contract = super::ModuleImportContract {
        namespace_exports: BTreeMap::from([(
            "consts".to_owned(),
            BTreeMap::from([("BASE".to_owned(), VisibilityTier::Public)]),
        )]),
        file_interfaces: BTreeMap::from([("consts".to_owned(), interface)]),
        ..Default::default()
    };
    let source = "+++ toml\nlocale = \"la\"\nedition = \"hyginus\"\n\n+++ faber\nimport from \"./consts\" consts\n\n@ public\n@ radix contract \"ordering\"\ninterface LegacyOrderable<T> {\n  fn compare(T other) → int\n}\n\nmain { print consts.BASE }\n\n+++ sexp hir\n(not-an-artifact)\n";
    let en = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English locale");
    let config = Config::default()
        .with_resolved_locale_pack(en)
        .with_explicit_edition(Edition::Balbus);
    let request = || AnalyzeRequest { cli_program: None, contract: contract.clone() };
    let unit = analyze_source_forced(&Session::new(config.clone()), "forced.fab", source, request())
        .expect("explicit English and Balbus plus the import contract are honored");
    assert!(
        unit.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::RadixAnnotationDeprecated))
    );
    let diagnostics = analyze_source_forced(
        &Session::new(config.clone().with_explicit_edition(Edition::Hyginus)),
        "forced.fab",
        source,
        request(),
    )
    .err()
    .expect("Hyginus must retire the annotation");
    assert!(
        diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::RadixAnnotationDeprecated) && d.is_error())
    );
    let no_import = analyze_source_forced(&Session::new(config), "forced.fab", source, AnalyzeRequest::default())
        .err()
        .expect("missing import contract must not be bypassed");
    assert!(
        no_import
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::TypeHasNoField)),
        "{no_import:?}"
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_forced_source_uses_edited_body_with_real_cached_artifact() {
    let session = Session::new(Config::default());
    let old = "main { print 1.0 }\n";
    let edited = "main { print 2.0 }\n";
    let cached = super::analyze_source(&session, "unit.fab", old, AnalyzeRequest::default()).unwrap();
    let artifact = crate::hir::serialize::from_analyzed(&cached, "old", "unit.fab");
    let payload = radix_hir_fhir::encode_sexp(&artifact).expect("artifact encodes");
    let dual = format!("+++ faber\n{edited}\n+++ sexp hir\n{payload}");
    let forced = analyze_source_forced(&session, "unit.fab", &dual, AnalyzeRequest::default())
        .expect("forced source analyzes edited body");
    let direct = super::analyze_source(&session, "unit.fab", edited, AnalyzeRequest::default()).unwrap();
    assert_eq!(forced.hir, direct.hir);
    assert_ne!(forced.hir, cached.hir, "old artifact must not replace the edited program");
}
