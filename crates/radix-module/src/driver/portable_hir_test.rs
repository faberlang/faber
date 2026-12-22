//! Portable section retention and forced-source driver regressions.

use super::{AnalyzeRequest, Config, Session, SexpIrKind, analyze_source_forced, peel_raw_source};
use crate::diagnostics::DiagnosticId;

#[cfg(feature = "hir-fhir")]
use crate::hir::visit::{HirVisitorMut, walk_expr_mut};

#[test]
fn portable_hir_peeling_retains_payload_stamp_and_program_identity() {
    let plain = peel_raw_source("plain.fab", "main {}\n").expect("source-only document");
    assert!(plain.has_program);
    assert!(plain.ir_sections().is_empty());
    let digest = "a".repeat(64);
    let raw = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {{}}\n\n+++ faber test\ntest \"t\" {{}}\n\n+++ sexp hir sha256:{digest}\n(artifact)\n"
    );
    let peeled = peel_raw_source("dual.fab", &raw).unwrap();
    assert!(peeled.has_program);
    assert_eq!(peeled.body, "main {}\n");
    assert!(peeled.test.is_some());
    assert_eq!(peeled.ir_sections().len(), 1);
    let section = peeled.ir_sections()[0];
    assert_eq!(section.kind, SexpIrKind::Hir);
    assert_eq!(section.digest, Some(digest.as_str()));
    assert_eq!(section.content, "(artifact)\n");
    assert_eq!(&raw[section.byte_offset as usize..], section.content);

    let raw = "+++ faber test\ntest \"t\" {}\n\n+++ sexp hir\n(artifact)\n";
    let peeled = peel_raw_source("test-and-ir.fab", raw).unwrap();
    assert!(!peeled.has_program, "test code is not the program body");
    assert!(peeled.test.is_some());
    assert_eq!(peeled.ir_sections()[0].digest, None);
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

    struct CorruptLiteral {
        changed: bool,
        replacement: Option<radix_types::TypeId>,
    }
    impl HirVisitorMut for CorruptLiteral {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if !self.changed && matches!(expr.kind, HirExpressionKind::Literal(_)) {
                self.changed = true;
                expr.ty = self.replacement;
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
    crate::hir::artifact::load_hir_sexp(&encode(&artifact)).expect("valid analyzed unit loads");

    for (location, error_type) in [
        ("root", false),
        ("provider", false),
        ("nested", false),
        ("root", true),
        ("provider", true),
        ("nested", true),
    ] {
        let mut invalid = artifact.clone();
        if location == "root" {
            invalid.provider_units.clear();
        }
        let (hir, types) = if location != "root" {
            let Some(ProviderCarriageEntryWire::Unit(unit)) = invalid.provider_units.get_mut("./provider") else {
                panic!("carried provider missing")
            };
            if location == "nested" {
                let Some(ProviderCarriageEntryWire::Unit(nested)) = unit.nested.get_mut("./nested") else {
                    panic!("nested provider missing")
                };
                (&mut nested.hir, &mut nested.types)
            } else {
                (&mut unit.hir, &mut unit.types)
            }
        } else {
            (&mut invalid.hir, &mut invalid.types)
        };
        let replacement = if error_type {
            let mut table = radix_types::TypeTable::from_snapshot(types.clone()).unwrap();
            let id = table.intern(radix_types::Type::Error);
            *types = table.snapshot();
            Some(id)
        } else {
            None
        };
        let mut corrupt = CorruptLiteral { changed: false, replacement };
        corrupt.visit_program_mut(hir);
        assert!(corrupt.changed, "fixture must contain a literal");
        let text = encode(&invalid);
        radix_hir_fhir::decode_sexp(&text).expect("codec permits missing and error expression types");
        let error = crate::hir::artifact::load_hir_sexp(&text)
            .err()
            .expect("loader must refuse incomplete expressions");
        assert!(matches!(error, HirArtifactError::MalformedSnapshot { kind: "HIR", .. }));
        let document = format!("+++ sexp hir\n{text}");
        assert!(
            super::analyze_source(&session, "invalid.fab", &document, AnalyzeRequest::default()).is_err(),
            "invalid {location} must not enter source-less analysis"
        );
    }
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_loader_accepts_analyzed_field_default() {
    let session = Session::new(Config::default().with_latin_locale());
    let source = "genus G {\n    varia signatus a = 1\n}\nincipit { nota \"ok\" }\n";
    let unit = super::analyze_source(&session, "default.fab", source, AnalyzeRequest::default())
        .expect("field default analyzes");
    let artifact = crate::hir::serialize::from_analyzed(&unit, "test", "default.fab");
    let text = radix_hir_fhir::encode_sexp(&artifact).expect("field default encodes");
    crate::hir::artifact::load_hir_sexp(&text).expect("valid field default must load");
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
    let source = "+++ toml\nlocale = \"la\"\nedition = \"hyginus\"\n\n+++ faber\nimport from \"./consts\" consts\n\n@ public\n@ radix contract \"ordering\"\ninterface LegacyOrderable<T> {\n  fn compare(T other) → signed\n}\n\nmain { print consts.BASE }\n\n+++ sexp hir\n(not-an-artifact)\n";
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

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_source_less_selects_and_checks_integrity() {
    use crate::codegen::Target;
    assert_eq!(
        super::portable_hir_payload_digest("abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let source = "main { print 1.0 }\n";
    let original = super::analyze_source_forced(&neutral, "unit.fab", source, AnalyzeRequest::default()).unwrap();
    let artifact = crate::hir::serialize::from_analyzed(&original, "source", "unit.fab");
    let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    let digest = super::portable_hir_payload_digest(&payload);
    for marker in [String::new(), format!(" sha256:{digest}")] {
        let document = format!("+++ toml\nlocale = \"en\"\n\n+++ sexp hir{marker}\n{payload}");
        let loaded = super::analyze_source(&neutral, "unit.fab", &document, AnalyzeRequest::default())
            .expect("source-less HIR is loaded");
        assert_eq!(loaded.hir, original.hir);
        assert!(analyze_source_forced(&neutral, "unit.fab", &document, AnalyzeRequest::default()).is_err());
    }
    let tests_only = format!("+++ faber test\nnot valid source !\n\n+++ sexp hir\n{payload}");
    let loaded = super::analyze_source(&neutral, "unit.fab", &tests_only, AnalyzeRequest::default())
        .expect("test sections are not the program");
    assert_eq!(loaded.hir, original.hir);
    let bad_digest = "0".repeat(64);
    let document = format!("+++ sexp hir sha256:{bad_digest}\n{payload}");
    let errors = super::analyze_source(&neutral, "unit.fab", &document, AnalyzeRequest::default())
        .err()
        .unwrap();
    assert!(
        errors
            .iter()
            .any(|d| d.issue() == Some("invalid_portable_hir"))
    );
    let document = format!("+++ sexp hir sha256:{digest}\n{payload} ");
    assert!(super::analyze_source(&neutral, "unit.fab", &document, AnalyzeRequest::default()).is_err());
    let invalid_edition = format!("+++ toml\nedition = \"future\"\n\n+++ sexp hir\n{payload}");
    let errors = super::analyze_source(&neutral, "unit.fab", &invalid_edition, AnalyzeRequest::default())
        .err()
        .unwrap();
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::PackageEditionUnsupported))
    );
    let invalid_locale = format!("+++ toml\nlocale = 17\n\n+++ sexp hir\n{payload}");
    let errors = super::analyze_source(&neutral, "unit.fab", &invalid_locale, AnalyzeRequest::default())
        .err()
        .unwrap();
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::NotAString))
    );
    let mut old = artifact;
    old.schema_version -= 1;
    let document = format!("+++ sexp hir\n{}", radix_hir_fhir::encode_sexp(&old).unwrap());
    assert!(super::analyze_source(&neutral, "unit.fab", &document, AnalyzeRequest::default()).is_err());
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_source_less_applies_consumer_import_policy() {
    use crate::codegen::Target;
    let neutral = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFhir),
    );
    let source = "importa python \"math\" m\n\nincipit { scribe m.pi }\n";
    let unit = analyze_source_forced(&neutral, "unit.fab", source, AnalyzeRequest::default()).unwrap();
    let payload = radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&unit, "", "unit.fab")).unwrap();
    let doc = format!("+++ sexp hir\n{payload}");
    super::analyze_source(&neutral, "unit.fab", &doc, AnalyzeRequest::default()).expect("neutral target accepts");
    let rust = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust),
    );
    let source_error = analyze_source_forced(&rust, "unit.fab", source, AnalyzeRequest::default())
        .err()
        .unwrap();
    let loaded_error = super::analyze_source(&rust, "unit.fab", &doc, AnalyzeRequest::default())
        .err()
        .unwrap();
    assert!(
        source_error
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ImportTargetBound))
    );
    assert!(
        loaded_error
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::ImportTargetBound))
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_dual_with_direct_imports_reuses_cache_on_provider_body_edit_and_invalidates_on_interface_change() {
    use crate::codegen::Target;
    let dir = tempfile::tempdir().unwrap();
    let provider_path = dir.path().join("provider.fab");
    let main_path = dir.path().join("main.fab");
    std::fs::write(
        &provider_path,
        "@ public\nfn double(signed x) → signed {\n    return x + x\n}\n",
    )
    .unwrap();
    let authored = "import from \"./provider\" let provider\nfn compute() → signed { return provider.double(21) }\nmain { compute() }\n";
    std::fs::write(&main_path, authored).unwrap();

    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let prepared = crate::program::prepare_program_module(&main_path, authored, &neutral).unwrap();
    let provider_interface = prepared
        .contract
        .file_interfaces
        .get("provider")
        .expect("provider interface")
        .clone();
    let original = crate::program::analyze_prepared_program_path(&neutral, &main_path, authored).unwrap();
    let artifact = crate::hir::serialize::from_analyzed(&original, "", "main.fab");
    assert!(
        !artifact.portable_policy.is_empty(),
        "warning-free neutral unit with direct imports must certify policy: diagnostics={:?} embedded={:?}",
        original.diagnostics,
        original.embedded_inputs,
    );
    let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();

    // Deliberately malformed consumer body: any lex/parse/semantic pass over
    // main.fab will fail, proving a cache hit bypassed the entire frontend.
    let malformed_body = "not valid !\n";
    let iface_digest = super::portable_hir_interface_digest("./provider", &provider_interface);
    let stamp = super::portable_hir_freshness_stamp(malformed_body, &[iface_digest.clone()]);
    let dual = format!("+++ faber\n{malformed_body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    std::fs::write(&main_path, &dual).unwrap();

    // 1. Fresh dual cache hit with matching direct import interface.
    let session_hit1 = Session::new(Config::default().with_target(Target::HirFhir));
    let hit1 = crate::program::analyze_prepared_program_path(&session_hit1, &main_path, &dual)
        .expect("matching direct-import dual stamp must bypass consumer frontend");
    assert_eq!(hit1.hir, original.hir);
    assert!(hit1.provider_units.get("./provider").is_some());

    // 2. Provider body-only edit (with shifted lines/comments and unchanged
    // exported interface): digest stays identical, cache stays valid, and the
    // returned provider carriage reflects the updated provider body.
    std::fs::write(
        &provider_path,
        "# body-only refactor with extra lines\n\n@ public\nfn double(signed x) → signed {\n    let signed y ← x * 2\n    return y\n}\n",
    )
    .unwrap();
    let session_hit2 = Session::new(Config::default().with_target(Target::HirFhir));
    let hit2 = crate::program::analyze_prepared_program_path(&session_hit2, &main_path, &dual)
        .expect("provider body-only edit with unchanged exports must keep cache hit");
    assert_eq!(hit2.hir, original.hir);
    let refreshed_provider = hit2
        .provider_units
        .get("./provider")
        .expect("fresh provider unit")
        .lock_unit()
        .unwrap();
    assert!(
        refreshed_provider
            .interner
            .to_string_table()
            .iter()
            .any(|s| s == "y"),
        "cache hit must attach the fresh provider unit from disk"
    );
    drop(refreshed_provider);

    // 3. Provider exported-interface change invalidates the cache and falls
    // back to parsing main.fab (which fails on the malformed body).
    std::fs::write(&provider_path, "@ public\nfn double(signed x) → float {\n    return 42.0\n}\n").unwrap();
    let session_miss = Session::new(Config::default().with_target(Target::HirFhir));
    assert!(
        crate::program::analyze_prepared_program_path(&session_miss, &main_path, &dual).is_err(),
        "changed direct exported interface must invalidate dual cache and fall back to source"
    );

    // 4. Adding a new public export also changes the exported interface digest.
    std::fs::write(
        &provider_path,
        "@ public\nfn double(signed x) → signed {\n    return x + x\n}\n@ public\nfn extra() → signed { return 1 }\n",
    )
    .unwrap();
    let session_miss2 = Session::new(Config::default().with_target(Target::HirFhir));
    assert!(
        crate::program::analyze_prepared_program_path(&session_miss2, &main_path, &dual).is_err(),
        "added public export must invalidate dual cache"
    );
}

#[cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
#[test]
fn portable_hir_source_less_lowers_validated_mir() {
    use crate::codegen::Target;
    use crate::mir::{MirLoweringOptions, dump_program, lower_analyzed_unit};
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let target = Session::new(Config::default().with_target(Target::MirClif));
    let source = "fn square(float x) → float { return x * x }\nmain { print square(3.0) }\n";
    let original = analyze_source_forced(&neutral, "unit.fab", source, AnalyzeRequest::default()).unwrap();
    let payload =
        radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&original, "", "unit.fab")).unwrap();
    let document = format!("+++ sexp hir\n{payload}");
    let loaded = super::analyze_source(&target, "unit.fab", &document, AnalyzeRequest::default()).unwrap();
    let direct = analyze_source_forced(&target, "unit.fab", source, AnalyzeRequest::default()).unwrap();
    let a = lower_analyzed_unit(direct.application_view(), MirLoweringOptions::default()).expect("source MIR");
    let b = lower_analyzed_unit(loaded.application_view(), MirLoweringOptions::default()).expect("loaded MIR");
    let expected = dump_program(a.validated.program());
    let actual = dump_program(b.validated.program());
    assert_eq!(actual, expected);
    assert!(!b.validated.program().functions.is_empty());

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("unit.fab");
    std::fs::write(&path, &document).unwrap();
    crate::program::compile::DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let prepared = crate::program::analyze_prepared_program_path(&target, &path, &document).unwrap();
    crate::program::compile::DISCOVERY_PARSE_COUNT.with(|count| assert_eq!(count.get(), 0));
    let c = lower_analyzed_unit(prepared.application_view(), MirLoweringOptions::default()).expect("prepared MIR");
    assert_eq!(dump_program(c.validated.program()), expected);
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_dual_import_free_selects_before_frontend_and_falls_back() {
    use crate::codegen::Target;
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let original =
        analyze_source_forced(&session, "unit.fab", "main {}\n", AnalyzeRequest::default()).expect("analyze producer");
    let artifact = crate::hir::serialize::from_analyzed(&original, "source", "unit.fab");
    let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
    // A freshness stamp is deliberately not an equivalence proof. This body
    // cannot lex/parse, so success demonstrates that no frontend ran on a hit.
    let body = "not valid !\n";
    let stamp = super::portable_hir_freshness_stamp(body, &[]);
    let document = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    let cached = super::analyze_source(&session, "unit.fab", &document, AnalyzeRequest::default())
        .expect("matching cache bypasses frontend");
    assert_eq!(cached.hir, original.hir);
    assert!(analyze_source_forced(&session, "unit.fab", &document, AnalyzeRequest::default()).is_err());
    let edited = document.replace("not valid !", "still not valid !");
    assert!(super::analyze_source(&session, "unit.fab", &edited, AnalyzeRequest::default()).is_err());

    let valid_body = "main { print 2 }\n";
    let valid_stamp = super::portable_hir_freshness_stamp(valid_body, &[]);
    let invalid_cache = format!("+++ faber\n{valid_body}\n+++ sexp hir sha256:{valid_stamp}\n(invalid)\n");
    let fallback = super::analyze_source(&session, "unit.fab", &invalid_cache, AnalyzeRequest::default())
        .expect("invalid cache falls back to source");
    let fresh = analyze_source_forced(&session, "unit.fab", valid_body, AnalyzeRequest::default()).unwrap();
    assert_eq!(fallback.hir, fresh.hir);
    let mut old = artifact;
    old.schema_version -= 1;
    let old_payload = radix_hir_fhir::encode_sexp(&old).unwrap();
    let old_document = format!("+++ faber\n{valid_body}\n+++ sexp hir sha256:{valid_stamp}\n{old_payload}");
    let fallback = super::analyze_source(&session, "unit.fab", &old_document, AnalyzeRequest::default())
        .expect("old schema falls back to source");
    assert_eq!(fallback.hir, fresh.hir);
}

#[cfg(feature = "hir-fhir")]
#[test]
fn sexp_hir_sha256_header_names_two_digests() {
    let bytes = "same-bytes\n";
    let payload = super::portable_hir_payload_digest(bytes);
    let freshness = super::portable_hir_freshness_stamp(bytes, &["b".into(), "a".into()]);
    assert_eq!(payload, handroll::sha256_hex(bytes.as_bytes()));
    assert_ne!(payload, freshness, "payload integrity is not the freshness stamp");
    let mut framed = Vec::new();
    framed.extend_from_slice(&radix_hir_fhir::SCHEMA_VERSION.to_be_bytes());
    framed.extend_from_slice(&(bytes.len() as u64).to_be_bytes());
    framed.extend_from_slice(bytes.as_bytes());
    for digest in ["a", "b"] {
        framed.extend_from_slice(&(digest.len() as u64).to_be_bytes());
        framed.extend_from_slice(digest.as_bytes());
    }
    assert_eq!(freshness, handroll::sha256_hex(&framed));
    let ir_only = format!("+++ sexp hir sha256:{payload}\n{bytes}");
    let dual = format!("+++ faber\n{bytes}+++ sexp hir sha256:{freshness}\n{bytes}");
    assert!(ir_only.contains("+++ sexp hir sha256:"));
    assert!(dual.contains("+++ sexp hir sha256:"));
    assert_ne!(
        ir_only.split("sha256:").nth(1).unwrap().split('\n').next(),
        dual.split("sha256:").nth(1).unwrap().split('\n').next()
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_freshness_stamp_orders_and_frames_inputs() {
    let a = vec!["first".to_owned(), "second".to_owned()];
    let b = vec!["second".to_owned(), "first".to_owned()];
    let stamp = super::portable_hir_freshness_stamp("λ\n", &a);
    assert_eq!(stamp, super::portable_hir_freshness_stamp("λ\n", &b));
    assert_ne!(stamp, super::portable_hir_freshness_stamp("λ!\n", &b));
    assert_ne!(stamp, super::portable_hir_freshness_stamp("λ\n", &["firstsecond".to_owned()]));
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_dual_target_requiring_semantic_checks_uses_source() {
    use crate::codegen::Target;
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let rust = Session::new(Config::default().with_target(Target::HirRust));
    let unit = analyze_source_forced(&neutral, "unit.fab", "main {}\n", AnalyzeRequest::default()).unwrap();
    let text = radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&unit, "", "unit.fab")).unwrap();
    let body = "not valid !\n";
    let stamp = super::portable_hir_freshness_stamp(body, &[]);
    let doc = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{text}");
    assert!(super::analyze_source(&neutral, "unit.fab", &doc, AnalyzeRequest::default()).is_ok());
    assert!(super::analyze_source(&rust, "unit.fab", &doc, AnalyzeRequest::default()).is_err());
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_dual_does_not_reuse_cache_with_reader_overrides_or_metadata() {
    use crate::codegen::Target;
    let config = Config::default().with_target(Target::HirFhir);
    let neutral = Session::new(config.clone());
    let unit = analyze_source_forced(&neutral, "unit.fab", "main {}\n", AnalyzeRequest::default()).unwrap();
    let text = radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&unit, "", "unit.fab")).unwrap();
    let body = "not valid !\n";
    let stamp = super::portable_hir_freshness_stamp(body, &[]);
    let dual = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{text}");
    assert!(super::analyze_source(&neutral, "unit.fab", &dual, AnalyzeRequest::default()).is_ok());
    let explicit = Session::new(config.with_latin_locale());
    assert!(super::analyze_source(&explicit, "unit.fab", &dual, AnalyzeRequest::default()).is_err());
    let metadata = format!("+++ toml\nlocale = \"en\"\n\n{dual}");
    assert!(super::analyze_source(&neutral, "unit.fab", &metadata, AnalyzeRequest::default()).is_err());
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_dual_unproven_imports_do_not_enter_fast_path() {
    use crate::codegen::Target;
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let producer = analyze_source_forced(&session, "unit.fab", "main {}\n", AnalyzeRequest::default()).unwrap();
    let payload =
        radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&producer, "", "unit.fab")).unwrap();
    let body = "not valid !\n";
    let stamp = super::portable_hir_freshness_stamp(body, &[]);
    let doc = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    let mut request = AnalyzeRequest::default();
    request
        .contract
        .namespace_seams
        .insert("provider".into(), true);
    assert!(
        super::analyze_source(&session, "unit.fab", &doc, request).is_err(),
        "an unresolved import contract must fall back"
    );

    let source = "import python \"math\" m\nmain { print m.pi }\n";
    let imported = analyze_source_forced(&session, "unit.fab", source, AnalyzeRequest::default()).unwrap();
    let payload =
        radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&imported, "", "unit.fab")).unwrap();
    let doc = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    assert!(
        super::analyze_source(&session, "unit.fab", &doc, AnalyzeRequest::default()).is_err(),
        "a cached import needs current import resolution"
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_source_less_prepared_path_skips_discovery_parse() {
    use crate::codegen::Target;
    use crate::program::compile::DISCOVERY_PARSE_COUNT;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("main.fab");
    let name = path.display().to_string();
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let source = "main { print 7 }\n";
    let original = analyze_source_forced(&neutral, &name, source, AnalyzeRequest::default()).unwrap();
    let payload =
        radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&original, "", "main.fab")).unwrap();
    let digest = super::portable_hir_payload_digest(&payload);
    let document = format!("+++ sexp hir sha256:{digest}\n{payload}");
    std::fs::write(&path, &document).unwrap();
    DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let loaded = crate::program::analyze_prepared_program_path(&neutral, &path, &document).unwrap();
    assert_eq!(loaded.hir, original.hir);
    DISCOVERY_PARSE_COUNT.with(|count| assert_eq!(count.get(), 0));

    let bad = format!("+++ sexp hir sha256:{}\n{payload}", "0".repeat(64));
    DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let errors = crate::program::analyze_prepared_program_path(&neutral, &path, &bad)
        .err()
        .unwrap();
    assert!(
        errors
            .iter()
            .any(|d| d.issue() == Some("invalid_portable_hir")),
        "{errors:?}"
    );
    DISCOVERY_PARSE_COUNT.with(|count| assert_eq!(count.get(), 0));

    let bad_locale = format!("+++ toml\nlocale = 42\n\n+++ sexp hir\n{payload}");
    let error = crate::program::prepare_program_module(&path, &bad_locale, &neutral)
        .err()
        .unwrap();
    assert_eq!(error.diagnostic_id, Some(DiagnosticId::NotAString));
    let explicit = Session::new(
        Config::default()
            .with_target(Target::HirFhir)
            .with_resolved_locale_pack(crate::locale::latin_locale_pack()),
    );
    let overridden = crate::program::analyze_prepared_program_path(&explicit, &path, &bad_locale);
    assert!(overridden.is_ok(), "{:?}", overridden.err());
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_prepared_path_selects_before_discovery_parse() {
    use crate::codegen::Target;
    use crate::program::compile::DISCOVERY_PARSE_COUNT;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("main.fab");
    let name = path.display().to_string();
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let source = "main {}\n";
    let unit = analyze_source_forced(&neutral, &name, source, AnalyzeRequest::default()).unwrap();
    let payload = radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&unit, "", "main.fab")).unwrap();
    let stamp = super::portable_hir_freshness_stamp(source, &[]);
    let doc = format!("+++ faber\n{source}\n+++ sexp hir sha256:{stamp}\n{payload}");
    std::fs::write(&path, &doc).unwrap();
    DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let cached = crate::program::analyze_prepared_program_path(&neutral, &path, &doc).unwrap();
    assert_eq!(cached.hir, unit.hir);
    DISCOVERY_PARSE_COUNT.with(|count| assert_eq!(count.get(), 0, "a fresh cache must skip discovery parsing"));

    let stale = doc.replace("main {}", "main { print 8 }");
    DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let analyzed = crate::program::analyze_prepared_program_path(&neutral, &path, &stale).unwrap();
    let fresh = analyze_source_forced(&neutral, &name, "main { print 8 }\n", AnalyzeRequest::default()).unwrap();
    assert_eq!(analyzed.hir, fresh.hir);
    assert_ne!(analyzed.hir, unit.hir);
    DISCOVERY_PARSE_COUNT.with(|count| assert!(count.get() > 0, "stale cache must discover source imports"));
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_prepared_forced_source_preserves_discovery_context() {
    use crate::codegen::Target;
    use crate::program::compile::DISCOVERY_PARSE_COUNT;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("main.fab");
    let name = root.display().to_string();
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let cached = analyze_source_forced(&session, &name, "main {}\n", AnalyzeRequest::default()).unwrap();
    let payload = radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&cached, "", "main.fab")).unwrap();
    let body = "main { print 2 }\n";
    let stamp = super::portable_hir_freshness_stamp(body, &[]);
    let dual = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let selected = crate::program::analyze_prepared_program_path(&session, &root, &dual).unwrap();
    DISCOVERY_PARSE_COUNT.with(|count| assert_eq!(count.get(), 0));
    assert_eq!(selected.hir, cached.hir);
    let forced = crate::program::analyze_prepared_program_path_forced_source(&session, &root, &dual).unwrap();
    DISCOVERY_PARSE_COUNT.with(|count| assert!(count.get() > 0));
    let direct = analyze_source_forced(&session, &name, body, AnalyzeRequest::default()).unwrap();
    assert_eq!(forced.hir, direct.hir);
    assert_ne!(forced.hir, selected.hir);
    let in_memory = crate::program::analyze_prepared_program_name_forced_source(&session, "<stdin>", &dual).unwrap();
    assert_eq!(in_memory.hir, direct.hir);

    std::fs::write(dir.path().join("provider.fab"), "@ public\nfn value() → signed { return 7 }\n").unwrap();
    let source = "+++ toml\nlocale = \"la\"\nedition = \"hyginus\"\n\n+++ faber\nimport from \"./provider\" provider\n@ public\n@ radix contract \"ordering\"\ninterface LegacyOrderable<T> { fn compare(T other) → signed }\nmain { print provider.value() }\n\n+++ sexp hir\n(invalid)\n";
    let english = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let config = Config::default()
        .with_target(Target::HirFhir)
        .with_resolved_locale_pack(english)
        .with_explicit_edition(crate::diagnostics::Edition::Balbus);
    let selected_context = Session::new(config.clone());
    let forced = crate::program::analyze_prepared_program_path_forced_source(&selected_context, &root, source).unwrap();
    let ordinary = crate::program::analyze_prepared_program_path(&selected_context, &root, source).unwrap();
    assert_eq!(forced.hir, ordinary.hir);
    assert!(
        forced
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::RadixAnnotationDeprecated))
    );
    assert!(forced.provider_units.get("./provider").is_some());
    let newer = Session::new(config.with_explicit_edition(crate::diagnostics::Edition::Hyginus));
    let errors = crate::program::analyze_prepared_program_path_forced_source(&newer, &root, source)
        .err()
        .unwrap();
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::RadixAnnotationDeprecated) && d.is_error())
    );
    let broken = source.replace("provider.value()", "provider.missing()");
    assert!(crate::program::analyze_prepared_program_path_forced_source(&selected_context, &root, &broken).is_err());
    let ir_only = format!("+++ sexp hir\n{payload}");
    assert!(crate::program::analyze_prepared_program_path_forced_source(&session, &root, &ir_only).is_err());
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_dual_external_embed_is_never_hidden_by_stamp() {
    use crate::codegen::Target;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("main.fab");
    let name = path.display().to_string();
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let data = dir.path().join("data.txt");
    for delimiter in ["\"data.txt\"", "«data.txt»"] {
        std::fs::write(&data, "old embedded contents").unwrap();
        let body = format!("const string VALUE = embed {delimiter}\nmain {{ print VALUE }}\n");
        std::fs::write(&path, &body).unwrap();
        let unit = analyze_source_forced(&session, &name, &body, AnalyzeRequest::default()).unwrap();
        let payload =
            radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&unit, "", "main.fab")).unwrap();
        let stamp = super::portable_hir_freshness_stamp(&body, &[]);
        let doc = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
        std::fs::write(&path, &doc).unwrap();
        std::fs::write(&data, "new embedded contents").unwrap();
        let loaded = super::analyze_source(&session, &name, &doc, AnalyzeRequest::default()).unwrap();
        assert_eq!(loaded.embedded_inputs, vec![data.canonicalize().unwrap()]);
        let strings = loaded.interner.to_string_table();
        assert!(strings.iter().any(|s| s == "new embedded contents"), "{strings:?}");
        assert!(!strings.iter().any(|s| s == "old embedded contents"));
    }
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_dual_target_specific_semantic_refusal_is_preserved() {
    use crate::codegen::Target;
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let rust = Session::new(Config::default().with_target(Target::HirRust));
    let source = "@ unstable rs\nfn later() → signed { return 2 }\nmain { later() }\n";
    let unit = analyze_source_forced(&neutral, "unit.fab", source, AnalyzeRequest::default()).unwrap();
    let payload = radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&unit, "", "unit.fab")).unwrap();
    let stamp = super::portable_hir_freshness_stamp(source, &[]);
    let doc = format!("+++ faber\n{source}\n+++ sexp hir sha256:{stamp}\n{payload}");
    assert!(super::can_select_import_free_dual(&neutral, "unit.fab", &doc));
    let errors = super::analyze_source(&rust, "unit.fab", &doc, AnalyzeRequest::default())
        .err()
        .unwrap();
    assert!(
        errors
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::NondumFunctionForTarget)),
        "{errors:?}"
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_prepared_source_less_skips_discovery_even_on_failure() {
    use crate::codegen::Target;
    use crate::program::compile::DISCOVERY_PARSE_COUNT;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("main.fab");
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let original =
        analyze_source_forced(&neutral, "main.fab", "main { print 1 }\n", AnalyzeRequest::default()).unwrap();
    let payload =
        radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&original, "", "main.fab")).unwrap();
    let document = format!("+++ faber test\nnot valid !\n\n+++ sexp hir\n{payload}");
    std::fs::write(&path, &document).unwrap();
    DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let loaded = crate::program::analyze_prepared_program_path(&neutral, &path, &document).unwrap();
    assert_eq!(loaded.hir, original.hir);
    DISCOVERY_PARSE_COUNT.with(|count| assert_eq!(count.get(), 0));

    let bad = format!("+++ sexp hir sha256:{}\n{payload}", "0".repeat(64));
    DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let errors = crate::program::analyze_prepared_program_path(&neutral, &path, &bad)
        .err()
        .unwrap();
    assert!(
        errors
            .iter()
            .any(|error| error.issue() == Some("invalid_portable_hir"))
    );
    DISCOVERY_PARSE_COUNT.with(|count| assert_eq!(count.get(), 0));

    let mut old = crate::hir::serialize::from_analyzed(&original, "", "main.fab");
    old.schema_version -= 1;
    let old_document = format!("+++ sexp hir\n{}", radix_hir_fhir::encode_sexp(&old).unwrap());
    DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let errors = crate::program::analyze_prepared_program_path(&neutral, &path, &old_document)
        .err()
        .unwrap();
    assert!(
        errors
            .iter()
            .any(|error| error.issue() == Some("invalid_portable_hir"))
    );
    DISCOVERY_PARSE_COUNT.with(|count| assert_eq!(count.get(), 0));

    let bad_locale = format!("+++ toml\nlocale = 17\n\n+++ sexp hir\n{payload}");
    let errors = crate::program::analyze_prepared_program_path(&neutral, &path, &bad_locale)
        .err()
        .unwrap();
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(DiagnosticId::NotAString))
    );

    let override_session = Session::new(
        Config::default()
            .with_resolved_locale_pack(crate::locale::latin_locale_pack())
            .with_target(Target::HirFhir),
    );
    assert!(
        crate::program::analyze_prepared_program_path(&override_session, &path, &bad_locale).is_ok(),
        "an explicit reader must take precedence over source metadata"
    );
    let bad_edition = format!("+++ toml\nedition = \"future\"\n\n+++ sexp hir\n{payload}");
    let errors = crate::program::analyze_prepared_program_path(&neutral, &path, &bad_edition)
        .err()
        .unwrap();
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(DiagnosticId::PackageEditionUnsupported))
    );

    // A decoded native import still needs the consumer target's admission.
    let latin = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFhir),
    );
    let source = "importa python \"math\" m\nincipit { scribe m.pi }\n";
    let native = analyze_source_forced(&latin, "main.fab", source, AnalyzeRequest::default()).unwrap();
    let payload = radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&native, "", "main.fab")).unwrap();
    let document = format!("+++ sexp hir\n{payload}");
    let rust = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust),
    );
    DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let errors = crate::program::analyze_prepared_program_path(&rust, &path, &document)
        .err()
        .unwrap();
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(DiagnosticId::ImportTargetBound))
    );
    DISCOVERY_PARSE_COUNT.with(|count| assert_eq!(count.get(), 0));
}

#[cfg(all(feature = "hir-fhir", feature = "hir-faber"))]
#[test]
fn portable_hir_source_less_path_keeps_generated_faber() {
    use crate::codegen::Target;
    use crate::program::compile::DISCOVERY_PARSE_COUNT;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("main.fab");
    let source = "main { print 1 }\n";
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let original = analyze_source_forced(&neutral, "main.fab", source, AnalyzeRequest::default()).unwrap();
    let payload =
        radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&original, "", "main.fab")).unwrap();
    let document = format!("+++ sexp hir\n{payload}");
    std::fs::write(&path, &document).unwrap();
    let session = Session::new(Config::default().with_target(Target::HirFaber));
    let direct = super::compile(&session, &path.display().to_string(), &document, Default::default());
    DISCOVERY_PARSE_COUNT.with(|count| count.set(0));
    let path_result = crate::program::compile_cli_path(&path, false, Target::HirFaber);
    DISCOVERY_PARSE_COUNT.with(|count| assert_eq!(count.get(), 0));
    let (Some(crate::Output::Faber(direct)), Some(crate::Output::Faber(loaded))) = (direct.output, path_result.output)
    else {
        panic!("both paths must emit Faber: {:?}", path_result.diagnostics);
    };
    assert!(!direct.code.trim().is_empty());
    assert_eq!(loaded.code, direct.code);

    std::fs::write(&path, format!("+++ faber\n{source}")).unwrap();
    let result = crate::program::compile_cli_path(&path, false, Target::HirFaber);
    let Some(crate::Output::Faber(authored)) = result.output else {
        panic!("authored source must emit")
    };
    assert_eq!(authored.code, source);
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_resource_identity_is_readmitted_for_the_consumer_target() {
    use crate::codegen::Target;
    let source = "functio identity(sermo s) → signatus ⇥ textus { redde s.resource_id(\"Connection\") }\n";
    let producer = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFhir),
    );
    let unit = analyze_source_forced(&producer, "provider.fab", source, AnalyzeRequest::default()).unwrap();
    let payload =
        radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&unit, "", "provider.fab")).unwrap();
    let document = format!("+++ sexp hir\n{payload}");
    let consumer = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::MirClif),
    );
    let errors = super::analyze_source(&consumer, "provider.fab", &document, AnalyzeRequest::default())
        .err()
        .unwrap();
    let ids: Vec<_> = errors
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.diagnostic_id)
        .collect();
    assert_eq!(ids, [Some(DiagnosticId::StreamResourceTargetUnsupported)]);
    let supported = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFhir),
    );
    super::analyze_source(&supported, "provider.fab", &document, AnalyzeRequest::default()).unwrap();
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_carried_resource_identity_is_readmitted_for_the_consumer_target() {
    use crate::codegen::Target;
    use std::path::Path;

    let producer = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFhir),
    );
    let source = "functio identity(sermo s) → signatus ⇥ textus { redde s.resource_id(\"Connection\") }\n";
    for nested in [false, true] {
        let mut root = analyze_source_forced(&producer, "root.fab", "", AnalyzeRequest::default()).unwrap();
        let provider = crate::program::provider_unit_for_target(&producer, Path::new("provider.fab"), source);
        assert!(provider.lock_unit().is_some());
        if nested {
            let parent = crate::program::provider_unit_for_target(&producer, Path::new("parent.fab"), "");
            parent
                .lock_unit_mut()
                .unwrap()
                .nested
                .insert("./provider", provider);
            root.provider_units.insert("./parent", parent);
        } else {
            root.provider_units.insert("./provider", provider);
        }
        for legacy in [false, true] {
            let mut artifact = crate::hir::serialize::from_analyzed(&root, "", "root.fab");
            let Some(radix_hir_fhir::ProviderCarriageEntryWire::Unit(provider)) =
                artifact.provider_units.values_mut().next()
            else {
                panic!("missing provider")
            };
            let provider = if nested {
                let Some(radix_hir_fhir::ProviderCarriageEntryWire::Unit(child)) = provider.nested.values_mut().next()
                else {
                    panic!("missing nested provider")
                };
                child
            } else {
                provider
            };
            assert!(provider.conversation_constructor.is_some());
            if legacy {
                provider.conversation_constructor = None;
            }
            let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
            let document = format!("+++ sexp hir\n{payload}");
            let consumer = Session::new(
                Config::default()
                    .with_latin_locale()
                    .with_target(Target::MirClif),
            );
            let errors = super::analyze_source(&consumer, "root.fab", &document, AnalyzeRequest::default())
                .err()
                .unwrap();
            let ids: Vec<_> = errors
                .iter()
                .filter(|d| d.is_error())
                .map(|d| d.diagnostic_id)
                .collect();
            assert_eq!(
                ids,
                [Some(DiagnosticId::StreamResourceTargetUnsupported)],
                "nested={nested}, legacy={legacy}"
            );
            super::analyze_source(&producer, "root.fab", &document, AnalyzeRequest::default()).unwrap();
        }
    }
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_real_import_resource_identity_refused_before_mir() {
    use crate::codegen::Target;
    let dir = tempfile::tempdir().unwrap();
    let provider_path = dir.path().join("provider.fab");
    let root_path = dir.path().join("main.fab");
    let provider = "@ publica\nfunctio identity(sermo s) → signatus ⇥ textus { redde s.resource_id(\"Connection\") }\n@ publica\nfunctio value() → signatus { redde 1 }\n";
    std::fs::write(&provider_path, provider).unwrap();
    let producer = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFhir),
    );
    let consumer = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::MirClif),
    );
    for body in ["incipit {}", "incipit { provider.value() }"] {
        let source = format!("importa ex \"./provider\" provider\n{body}\n");
        std::fs::write(&root_path, &source).unwrap();
        let unit = crate::program::analyze_prepared_program_path(&producer, &root_path, &source)
            .expect("real import analyzes for producer");
        assert!(unit.provider_units.get("./provider").is_some(), "real provider must be carried");
        let artifact = crate::hir::serialize::from_analyzed(&unit, "", "main.fab");
        let payload = radix_hir_fhir::encode_sexp(&artifact).unwrap();
        let document = format!("+++ sexp hir\n{payload}");
        std::fs::write(&root_path, &document).unwrap();
        let errors = crate::program::analyze_prepared_program_path(&consumer, &root_path, &document)
            .err()
            .expect("consumer must refuse");
        let ids: Vec<_> = errors
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.diagnostic_id)
            .collect();
        assert_eq!(ids, [Some(DiagnosticId::StreamResourceTargetUnsupported)], "{body}");
    }
}
