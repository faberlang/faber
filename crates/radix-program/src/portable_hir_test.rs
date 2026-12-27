//! Package discovery must not silently turn source-less IR into an empty program.

use super::*;

#[test]
fn portable_hir_package_refuses_source_less_ir_but_keeps_authored_source() {
    let dir = temp_root("portable-hir-source-required");
    let entry = dir.join("main.fab");
    let config = Config::default();
    for text in [
        "+++ sexp hir\n(artifact)\n",
        "+++ faber test\ntest \"t\" {}\n\n+++ sexp hir\n(artifact)\n",
    ] {
        fs::write(&entry, text).expect("write source-less document");
        let Err(diagnostics) = analyze_package(&config, &entry, &test_seams()) else {
            panic!("source-less IR must not become an empty analyzed package");
        };
        let expected_issue = if cfg!(feature = "hir-fhir") {
            "invalid_portable_hir"
        } else {
            "portable_hir_source_required"
        };
        let expected_id = if cfg!(feature = "hir-fhir") {
            DiagnosticId::InvalidFrontmatter
        } else {
            DiagnosticId::PackageBuildFailed
        };
        assert!(
            diagnostics.iter().any(|diagnostic| {
                diagnostic.diagnostic_id == Some(expected_id)
                    && diagnostic.issue() == Some(expected_issue)
            }),
            "unexpected diagnostics: {diagnostics:?}"
        );
    }

    let digest = "a".repeat(64);
    let source = format!(
        "+++ faber\n@ public\nfn item_value() → signed {{ return 1 }}\n\nmain {{ print item_value() }}\n\n+++ faber test\ntest \"t\" {{}}\n\n+++ sexp hir sha256:{digest}\n(not-an-artifact)\n"
    );
    fs::write(&entry, &source).expect("write authored document");
    let spec = discover_package(&entry).expect("discover");
    let resolver = LibraryResolver::with_optional_home(None);
    let files = load_package_with_config(&spec, &resolver, &config, true, None, &test_seams())
        .expect("load authored document and its tests");
    let program = files
        .iter()
        .find(|file| file.path == entry)
        .expect("program unit");
    assert!(program.has_program);
    assert_eq!(program.ir_sections.len(), 1);
    let ir = &program.ir_sections[0];
    assert_eq!(ir.digest.as_deref(), Some(digest.as_str()));
    assert_eq!(&program.raw_source[ir.start..ir.end], "(not-an-artifact)\n");
    let test_unit = files
        .iter()
        .find(|file| file.path != entry)
        .expect("test unit");
    assert!(!test_unit.has_program);
    assert!(
        test_unit.source.contains("item_value"),
        "the implicit self-import must be appended"
    );
    assert!(
        test_unit.ir_sections.is_empty(),
        "the program cache does not belong to its test unit"
    );
    let package = analyze_package(&config, &entry, &test_seams())
        .expect("a dual document must still analyze its authored source");
    assert!(
        package
            .entry_node()
            .expect("entry")
            .analysis
            .hir
            .entry
            .is_some()
    );
    fs::remove_dir_all(&dir).expect("remove fixture");
}

#[test]
fn portable_hir_package_preserves_empty_program_identity() {
    let dir = temp_root("portable-hir-empty-source");
    let entry = dir.join("main.fab");
    let config = Config::default();
    let resolver = LibraryResolver::with_optional_home(None);
    for source in ["", " \t\n", "#!/usr/bin/env fsh\n"] {
        fs::write(&entry, source).unwrap();
        let spec = discover_package(&entry).expect("discover marker-free source");
        let files = load_package_with_config(&spec, &resolver, &config, false, None, &test_seams())
            .expect("load marker-free source");
        let program = files
            .iter()
            .find(|file| file.path == entry)
            .expect("program unit");
        assert!(
            program.has_program,
            "marker-free input is a program: {source:?}"
        );
        let ordinary =
            analyze_package(&config, &entry, &test_seams()).expect("ordinary package analysis");
        let forced = analyze_package_forced_source(&config, &entry, &test_seams())
            .expect("forced package analysis");
        assert_eq!(
            forced.entry_node().unwrap().analysis.hir,
            ordinary.entry_node().unwrap().analysis.hir
        );
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn portable_hir_package_forced_source_preserves_import_context() {
    fn locale(
        path: &Path,
        id: Option<&str>,
    ) -> Result<Option<radix_module::locale::LocalePack>, Box<Diagnostic>> {
        if id == Some("la") {
            Ok(Some(radix_module::locale::latin_locale_pack()))
        } else {
            default_locale_pack(path, id)
        }
    }
    let seams = AnalysisSeams {
        locale_loader: locale,
        ..test_seams()
    };
    let dir = temp_root("portable-hir-forced-package");
    let entry = dir.join("main.fab");
    fs::write(
        dir.join("thing.fab"),
        "@ public\nfn label() → string { return \"ok\" }\n",
    )
    .unwrap();
    let source = "+++ toml\nlocale = \"la\"\nedition = \"balbus\"\n\n+++ faber\nimporta ex \"./thing\" sit thing\n\nincipit { nota thing.label() }\n\n+++ sexp hir\n(not-an-artifact)\n";
    fs::write(&entry, source).unwrap();
    let package = analyze_package_forced_source(&Config::default(), &entry, &seams)
        .expect("forced analysis honors the resolved sibling import and reader");
    assert_eq!(package.nodes.len(), 2);
    let unit = package.entry_node().expect("entry");
    assert_eq!(
        unit.locale_pack
            .as_ref()
            .map(|pack| pack.metadata.id.as_str()),
        Some("la")
    );
    assert!(
        unit.namespace_exports
            .get("thing")
            .is_some_and(|exports| exports.contains_key("label"))
    );
    assert!(unit.analysis.provider_units.get("./thing").is_some());

    fs::write(&entry, source.replace("thing.label()", "thing.absent()")).unwrap();
    let Err(diagnostics) = analyze_package_forced_source(&Config::default(), &entry, &seams) else {
        panic!("forced analysis must not use the stale HIR in place of broken source");
    };
    assert!(
        diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::NamespaceMissingExport)),
        "{diagnostics:?}"
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_package_selects_standalone_before_source_frontend() {
    use radix_module::codegen::Target;
    use radix_module::driver::{
        AnalyzeRequest, Session, analyze_source_forced, portable_hir_freshness_stamp,
    };

    let dir = temp_root("portable-hir-preparse");
    let entry = dir.join("main.fab");
    let config = Config::default().with_target(Target::HirFhir);
    let session = Session::new(config.clone());
    let original = analyze_source_forced(
        &session,
        "main.fab",
        "fn square(signed x) → signed { return x * x }\nmain { square(7) }\n",
        AnalyzeRequest::default(),
    )
    .unwrap();
    assert!(radix_module::driver::portable_hir_has_standalone_graph(
        &original
    ));
    let payload = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
        &original, "", "main.fab",
    ))
    .unwrap();
    // The stamp is not an equivalence proof: this deliberately malformed body
    // makes any discovery lex/parse or semantic analysis fail.
    let body = "not valid !\n";
    let stamp = portable_hir_freshness_stamp(body, &[]);
    let document = format!("+++ faber\n{body}\n+++ sexp hir sha256:{stamp}\n{payload}");
    fs::write(&entry, &document).unwrap();
    let package =
        analyze_package(&config, &entry, &test_seams()).expect("cache hit must not parse source");
    assert_eq!(package.entry_node().unwrap().analysis.hir, original.hir);
    let with_test = document.replace(
        "\n+++ sexp hir",
        "\n+++ faber test\ntest \"separate\" {}\n\n+++ sexp hir",
    );
    fs::write(&entry, &with_test).unwrap();
    let package = analyze_package(&config, &entry, &test_seams())
        .expect("a test section is not the authored program body");
    assert_eq!(package.entry_node().unwrap().analysis.hir, original.hir);
    assert!(analyze_package_forced_source(&config, &entry, &test_seams()).is_err());
    fs::write(&entry, document.replace("not valid !", "still invalid !")).unwrap();
    assert!(
        analyze_package(&config, &entry, &test_seams()).is_err(),
        "stale cache must parse source"
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
#[test]
fn portable_hir_package_loads_source_less_standalone_and_checks_integrity() {
    use radix_module::codegen::Target;
    use radix_module::driver::{
        AnalyzeRequest, Session, analyze_source_forced, portable_hir_payload_digest,
    };
    let dir = temp_root("portable-hir-source-less-entry");
    let entry = dir.join("main.fab");
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let source = "fn square(signed x) → signed { return x * x }\nmain { print square(7) }\n";
    let original =
        analyze_source_forced(&neutral, "main.fab", source, AnalyzeRequest::default()).unwrap();
    assert!(!original.hir.items.is_empty());
    assert!(radix_module::driver::portable_hir_has_standalone_graph(
        &original
    ));
    let payload = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
        &original, "", "main.fab",
    ))
    .unwrap();
    let digest = portable_hir_payload_digest(&payload);
    let document = format!("+++ sexp hir sha256:{digest}\n{payload}");
    fs::write(&entry, &document).unwrap();
    let target = Target::MirClif;
    let config = Config::default().with_target(target);
    let package =
        analyze_package(&config, &entry, &test_seams()).expect("load and admit source-less entry");
    let unit = &package.entry_node().unwrap().analysis;
    assert!(unit.hir.entry.is_some());
    radix_module::mir::lower_analyzed_unit(
        unit.application_view(),
        radix_module::mir::MirLoweringOptions::default(),
    )
    .expect("lower source-less entry to MIR");
    crate::mir::check_package_scena_route(&config, &entry, &crate::test_support::test_mir_seams())
        .expect("package MIR route accepts source-less entry");
    assert!(
        analyze_package_forced_source(
            &Config::default().with_target(target),
            &entry,
            &test_seams()
        )
        .is_err()
    );

    // A public declaration needs an export inventory, so it cannot be
    // silently represented by the empty standalone discovery graph.
    let public = analyze_source_forced(
        &neutral,
        "main.fab",
        "@ public\nfn value() → signed { return 1 }\nmain {}\n",
        AnalyzeRequest::default(),
    )
    .unwrap();
    assert!(!radix_module::driver::portable_hir_has_standalone_graph(
        &public
    ));
    let public_payload = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
        &public, "", "main.fab",
    ))
    .unwrap();
    fs::write(&entry, format!("+++ sexp hir\n{public_payload}")).unwrap();
    let Err(errors) = analyze_package(&Config::default(), &entry, &test_seams()) else {
        panic!("a missing export inventory must fail closed");
    };
    assert!(
        errors
            .iter()
            .any(|error| error.issue() == Some("portable_hir_source_required"))
    );

    let with_test = format!("+++ faber test\ntest \"separate\" {{}}\n\n{document}");
    fs::write(&entry, &with_test).unwrap();
    assert!(
        analyze_package(
            &Config::default().with_target(Target::MirClif),
            &entry,
            &test_seams()
        )
        .is_ok()
    );
    assert!(analyze_package_forced_source(&Config::default(), &entry, &test_seams()).is_err());

    let with_metadata = format!("+++ toml\nlocale = \"en\"\nedition = \"balbus\"\n\n{document}");
    fs::write(&entry, &with_metadata).unwrap();
    let package = analyze_package(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_seams(),
    )
    .expect("metadata and source-less HIR share the package reader context");
    assert_eq!(
        package
            .entry_node()
            .unwrap()
            .locale_pack
            .as_ref()
            .unwrap()
            .metadata
            .id,
        "en"
    );
    fs::write(&entry, with_metadata.replace("balbus", "not-an-edition")).unwrap();
    let Err(errors) = analyze_package(&Config::default(), &entry, &test_seams()) else {
        panic!("invalid edition must be rejected before HIR admission");
    };
    assert!(
        errors
            .iter()
            .any(|error| error.diagnostic_id == Some(DiagnosticId::PackageEditionUnsupported)),
        "{errors:?}"
    );

    let mut old = radix_module::hir::serialize::from_analyzed(&original, "", "main.fab");
    old.schema_version -= 1;
    fs::write(
        &entry,
        format!(
            "+++ sexp hir\n{}",
            radix_hir_fhir::encode_sexp(&old).unwrap()
        ),
    )
    .unwrap();
    let Err(errors) = analyze_package(&Config::default(), &entry, &test_seams()) else {
        panic!("unsupported schema must fail without source fallback");
    };
    assert!(
        errors
            .iter()
            .any(|error| error.issue() == Some("invalid_portable_hir")),
        "{errors:?}"
    );

    // A valid wire payload is not target admission: a Python-native import
    // cannot be consumed by a non-Python target, even without provider files.
    let source = "import python \"math\" m\nmain { print m.pi }\n";
    let native =
        analyze_source_forced(&neutral, "main.fab", source, AnalyzeRequest::default()).unwrap();
    let native = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
        &native, "", "main.fab",
    ))
    .unwrap();
    fs::write(&entry, format!("+++ sexp hir\n{native}")).unwrap();
    let direct = radix_module::driver::analyze_source(
        &Session::new(Config::default().with_target(Target::MirClif)),
        "main.fab",
        &format!("+++ sexp hir\n{native}"),
        AnalyzeRequest::default(),
    )
    .err()
    .expect("target admission must reject native Python import");
    let Err(package_errors) = analyze_package(
        &Config::default().with_target(Target::MirClif),
        &entry,
        &test_seams(),
    ) else {
        panic!("package must not treat decoding as target admission");
    };
    assert!(
        direct.iter().any(|a| a.diagnostic_id.is_some()
            && package_errors
                .iter()
                .any(|b| a.diagnostic_id == b.diagnostic_id)),
        "{package_errors:?}"
    );

    fs::write(&entry, document.replace(&digest, &"0".repeat(64))).unwrap();
    let errors = match analyze_package(&Config::default(), &entry, &test_seams()) {
        Ok(_) => panic!("tampered IR must fail closed"),
        Err(errors) => errors,
    };
    assert!(
        errors
            .iter()
            .any(|error| error.issue() == Some("invalid_portable_hir")),
        "{errors:?}"
    );
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(feature = "hir-fhir", feature = "mir-clif"))]
#[test]
fn portable_hir_carried_provider_rejects_real_node_identity_collision() {
    use radix_module::codegen::Target;
    use radix_module::driver::{Session, portable_hir_payload_digest};

    let dir = temp_root("portable-hir-collision");
    let entry = dir.join("main.fab");
    fs::write(
        dir.join("inner.fab"),
        "@ public\nfn base() → signed { return 20 }\n",
    )
    .unwrap();
    fs::write(
        dir.join("outer.fab"),
        "import from \"./inner\" inner\n@ public\nfn answer() → signed { return inner.base() + 22 }\n",
    )
    .unwrap();
    let source = "import from \"./outer\" outer\nmain { print outer.answer() }\n";
    fs::write(&entry, source).unwrap();
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let original =
        radix_module::program::analyze_prepared_program_path(&neutral, &entry, source).unwrap();
    let payload = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
        &original, "", "main.fab",
    ))
    .unwrap();
    let digest = portable_hir_payload_digest(&payload);
    let document = format!("+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:{digest}\n{payload}");
    fs::remove_file(dir.join("outer.fab")).unwrap();
    fs::remove_file(dir.join("inner.fab")).unwrap();
    let clif_config = Config::default().with_target(Target::MirClif);
    // Directory discovery currently refuses source-less entries before expansion,
    // including when a real sibling has the carried provider's identity.
    fs::write(&entry, &document).unwrap();
    fs::write(
        dir.join("outer.fab"),
        "@ public\nfn answer() → signed { return 99 }\n",
    )
    .unwrap();
    let errors = match analyze_package(&clif_config, &dir, &test_seams()) {
        Ok(_) => panic!("mixed package must not silently link a sibling"),
        Err(errors) => errors,
    };
    assert!(
        errors
            .iter()
            .any(|error| error.issue() == Some("portable_hir_source_required")),
        "{errors:?}"
    );
    fs::remove_file(dir.join("outer.fab")).unwrap();
    // Renaming the entry to a carried provider's path must not replace the entry.
    let outer_entry = dir.join("outer.fab");
    fs::write(&outer_entry, &document).unwrap();
    let errors = match analyze_package(&clif_config, &outer_entry, &test_seams()) {
        Ok(_) => panic!("colliding real entry must be rejected"),
        Err(errors) => errors,
    };
    assert!(
        errors
            .iter()
            .any(|error| error.issue() == Some("carried_provider_module_collision")),
        "{errors:?}"
    );
    fs::remove_file(&outer_entry).unwrap();
    // The same check applies to a provider nested inside another carried unit.
    let inner_entry = dir.join("inner.fab");
    fs::write(&inner_entry, &document).unwrap();
    let errors = match analyze_package(&clif_config, &inner_entry, &test_seams()) {
        Ok(_) => panic!("colliding nested provider must be rejected"),
        Err(errors) => errors,
    };
    assert!(
        errors
            .iter()
            .any(|error| error.issue() == Some("carried_provider_module_collision")),
        "{errors:?}"
    );
    fs::remove_file(&inner_entry).unwrap();

    fs::remove_dir_all(dir).unwrap();
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_section_warnings_are_reported_once() {
    use radix_module::codegen::Target;
    use radix_module::driver::{
        AnalyzeRequest, Session, analyze_source_forced, portable_hir_freshness_stamp,
        portable_hir_payload_digest,
    };

    let dir = temp_root("portable-hir-section-warning");
    let entry = dir.join("main.fab");
    let config = Config::default().with_target(Target::HirFhir);
    let neutral = Session::new(config.clone());
    // A standalone unit: an entry and no exported surface, so the package may
    // select its portable artifact before parsing the authored body.
    let body = "fn square(signed x) → signed { return x * x }\nmain { square(7) }\n";
    let original = analyze_source_forced(&neutral, "main.fab", body, AnalyzeRequest::default())
        .expect("analyze standalone unit");
    assert!(radix_module::driver::portable_hir_has_standalone_graph(
        &original
    ));
    let payload = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
        &original, "", "main.fab",
    ))
    .expect("encode HIR payload");
    // A base64 stream section whose single line is wider than the MIME width:
    // a PARSE052 `base64_line_too_long` warning carried by the document itself.
    let bytes = vec![b'x'; 60];
    let encoded = handroll::base64::encode_wrapped(&bytes).replace('\n', "");
    assert!(encoded.len() > handroll::base64::MIME_LINE_WIDTH);
    let stream = format!(
        "+++ base64 stdout sha256:{}\n{encoded}\n\n",
        handroll::sha256_hex(&bytes)
    );
    let warning_count = |package: &AnalyzedProgram| {
        package
            .diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::Base64LineTooLong))
            .count()
    };

    // A dual document selects its cached HIR; the warning belongs to the peeled
    // document, not to the artifact.
    let dual = format!(
        "+++ faber\n{body}{stream}+++ sexp hir sha256:{}\n{payload}",
        portable_hir_freshness_stamp(body, &[])
    );
    fs::write(&entry, &dual).unwrap();
    let package = analyze_package(&config, &entry, &test_seams()).expect("dual document analyzes");
    assert_eq!(warning_count(&package), 1, "{:?}", package.diagnostics);

    // A source-less IR-only entry carries the same warning through admission.
    let ir_only = format!(
        "{stream}+++ sexp hir sha256:{}\n{payload}",
        portable_hir_payload_digest(&payload)
    );
    fs::write(&entry, &ir_only).unwrap();
    let package =
        analyze_package(&config, &entry, &test_seams()).expect("IR-only document analyzes");
    assert_eq!(warning_count(&package), 1, "{:?}", package.diagnostics);

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn portable_lir_section_is_classified_as_ignored_in_package_analysis() {
    use radix_module::driver::{SexpIrAnalysisRole, SexpIrKind};

    assert_eq!(SexpIrKind::Lir.analysis_role(), SexpIrAnalysisRole::Ignored);

    let dir = temp_root("portable-lir-analysis-classification");
    let entry = dir.join("main.fab");
    let config = Config::default();

    // Source-less LIR-only document is refused just like other non-HIR IR-only sections.
    fs::write(
        &entry,
        "+++ sexp lir\n(lir (schema 1) (target \"clif-host\"))\n",
    )
    .expect("write source-less lir");
    let Err(diagnostics) = analyze_package(&config, &entry, &test_seams()) else {
        panic!("source-less LIR must not become an empty analyzed package");
    };
    let expected_issue = if cfg!(feature = "hir-fhir") {
        "invalid_portable_hir"
    } else {
        "portable_hir_source_required"
    };
    assert!(
        diagnostics
            .iter()
            .any(|diagnostic| diagnostic.issue() == Some(expected_issue)),
        "unexpected diagnostics: {diagnostics:?}"
    );

    // Dual document carrying a stamped LIR section records it in `ir_sections`
    // and ignores its payload during analysis of the authored program.
    let digest = "c".repeat(64);
    let source = format!(
        "+++ faber\n@ public\nfn item_value() → signed {{ return 7 }}\n\nmain {{ print item_value() }}\n\n+++ faber test\ntest \"t\" {{}}\n\n+++ sexp lir sha256:{digest}\n(not-valid-lir)\n"
    );
    fs::write(&entry, &source).expect("write dual lir");
    let spec = discover_package(&entry).expect("discover");
    let resolver = LibraryResolver::with_optional_home(None);
    let files = load_package_with_config(&spec, &resolver, &config, true, None, &test_seams())
        .expect("load dual LIR document");
    let program = files
        .iter()
        .find(|file| file.path == entry)
        .expect("program unit");
    assert!(program.has_program);
    assert_eq!(program.ir_sections.len(), 1);
    let ir = &program.ir_sections[0];
    assert_eq!(ir.kind, SexpIrKind::Lir);
    assert_eq!(ir.digest.as_deref(), Some(digest.as_str()));
    assert_eq!(&program.raw_source[ir.start..ir.end], "(not-valid-lir)\n");
    let test_unit = files
        .iter()
        .find(|file| file.path != entry)
        .expect("test unit");
    assert!(
        test_unit.ir_sections.is_empty(),
        "the program LIR section does not belong to its test unit"
    );

    let package = analyze_package(&config, &entry, &test_seams()).expect(
        "a dual document with an ignored LIR section must still analyze its authored source",
    );
    assert!(
        package
            .entry_node()
            .expect("entry")
            .analysis
            .hir
            .entry
            .is_some()
    );
    fs::remove_dir_all(&dir).expect("remove fixture");
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_standalone_error_uses_source_scopes() {
    use radix_module::codegen::Target;
    use radix_module::diagnostics::Severity;
    use radix_module::driver::{
        AnalyzeRequest, Session, analyze_source_forced, portable_hir_freshness_stamp,
    };

    let dir = temp_root("portable-scoped-error");
    let entry = dir.join("main.fab");
    let config = Config::default().with_target(Target::HirFhir);
    let session = Session::new(config.clone());
    let original = analyze_source_forced(
        &session,
        "main.fab",
        "fn square(signed x) → signed { return x * x }\nmain { square(7) }\n",
        AnalyzeRequest::default(),
    )
    .unwrap();
    let payload = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
        &original, "", "main.fab",
    ))
    .unwrap();
    for (level, expected) in [
        ("allow", None),
        ("warn", Some(Severity::Warning)),
        ("deny", Some(Severity::Error)),
    ] {
        let body = format!(
            "@ faber deprecated \"use v2\"\nfn old_fn() → signed {{ return 1 }}\n\n@ faber {level}(deprecated)\nfn caller() → signed {{\n    let signed x ← old_fn()\n    return \"not an int\"\n}}\n"
        );
        let stamp = portable_hir_freshness_stamp(&body, &[]);
        let document = format!("+++ faber\n{body}+++ sexp hir sha256:{stamp}\n{payload}");
        fs::write(&entry, &document).unwrap();
        assert!(radix_module::driver::can_select_standalone_dual(
            &session,
            &entry.display().to_string(),
            &document
        ));
        super::super::FORCE_PORTABLE_SOURCE.set(true);
        let result = analyze_package(&config, &entry, &test_seams());
        assert!(
            !super::super::FORCE_PORTABLE_SOURCE.replace(false),
            "package analysis must select the portable placeholder"
        );
        let diagnostics = result.err().expect("hard error must reject analysis");
        assert!(
            diagnostics
                .iter()
                .any(|d| d.is_error() && d.diagnostic_id() != Some(DiagnosticId::DeprecatedApiUse)),
            "{diagnostics:?}"
        );
        let deprecations: Vec<_> = diagnostics
            .iter()
            .filter(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
            .map(|d| d.severity)
            .collect();
        assert_eq!(
            deprecations,
            expected.into_iter().collect::<Vec<_>>(),
            "{level}: {diagnostics:?}"
        );
    }
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(feature = "hir-fhir")]
#[test]
fn imported_entry_leaves_no_dangling_hir_in_transport() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let entry = dir.join("main.fab");
    fs::write(
        dir.join("helper.fab"),
        "@ public\nfn twice(signed x) → signed { return x + x }\nmain { let signed n ← twice(3)\n twice(n) }\n",
    )
    .unwrap();
    fs::write(
        &entry,
        "import from \"./helper\"\nmain { helper.twice(4) }\n",
    )
    .unwrap();
    let config = Config::default().with_target(radix_module::codegen::Target::HirFhir);
    let package = analyze_package(&config, &entry, &test_seams()).expect("analyze sibling");
    assert_eq!(package.nodes.len(), 2);
    for node in package.nodes.values() {
        let unit = &node.analysis;
        assert_eq!(unit.hir.entry.is_some(), node.is_entry);
        assert!(!unit.hir.items.is_empty());
        let artifact = radix_module::hir::serialize::from_analyzed(unit, "", "unit.fab");
        let payload = radix_hir_fhir::encode_sexp(&artifact).expect("coherent HIR");
        radix_hir_fhir::decode_sexp(&payload).expect("load transported module");
    }
}

#[cfg(all(feature = "hir-fhir", feature = "package-mir"))]
#[test]
fn mounted_commands_retain_global_bindings_and_implicit_console_in_portable_hir() {
    let temp = tempfile::tempdir().expect("temporary package");
    let dir = temp.path();
    fs::write(
        dir.join("main.fab"),
        "import from \"./jobs\" * as jobs\n@ cli \"tool\"\n@ option verbose long \"verbose\" type bool global\n@ commands \"jobs\" ex jobs\nmain args args {}\n",
    )
    .expect("entry");
    fs::write(
        dir.join("jobs.fab"),
        "@ command \"run\"\nfn run() args args { print args.verbose }\n",
    )
    .expect("command");
    let config = Config::default()
        .with_target(radix_module::codegen::Target::HirFhir)
        .with_library_home(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../native"));
    let package = analyze_package(
        &config,
        dir,
        &crate::test_support::test_mir_seams().analysis,
    )
    .expect("mount the command");
    assert_eq!(package.nodes.len(), 2);
    for node in package.nodes.values() {
        let unit = &node.analysis;
        radix_module::services::validate_analyzed_for_portable_hir("unit.fab", unit)
            .expect("no failed provider analysis");
        let mut artifact = radix_module::hir::serialize::from_analyzed(unit, "", "unit.fab");
        let wire = radix_hir_fhir::encode_sexp(&artifact).expect("encode mounted command");
        radix_hir_fhir::decode_sexp(&wire).expect("all definitions resolve in their own module");
        if node.is_entry {
            let Some(radix_hir_fhir::ProviderCarriageEntryWire::Unit(provider)) =
                artifact.provider_units.get_mut("./jobs")
            else {
                panic!("missing command provider");
            };
            let namespace = provider
                .interner
                .iter()
                .position(|s| s == "norma:console#deprecated-io")
                .expect("implicit namespace");
            let (_, interface) = provider
                .resolver
                .file_interfaces
                .iter_mut()
                .find(|(name, _)| name.0 as usize == namespace)
                .expect("implicit interface");
            interface
                .identity
                .as_mut()
                .expect("console identity")
                .module_path = vec!["unrelated".to_owned()];
            let invalid =
                radix_hir_fhir::encode_sexp(&artifact).expect("serialize invalid fixture");
            assert!(matches!(
                radix_hir_fhir::decode_sexp(&invalid),
                Err(radix_hir_fhir::HirArtifactError::DanglingIndex { kind: "DefId", .. })
            ));
        }
    }
}

#[test]
fn multi_module_space_portable_hir_roundtrip_preserves_identities_and_order() {
    let dir = temp_root("portable-hir-spaces");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"spaces-demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .unwrap();
    fs::create_dir_all(dir.join("src")).unwrap();
    fs::write(
        dir.join("src/geom.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nspace Grid<size N> {\n    axis size row ∈ [0, 1]\n    axis size col ∈ [0, 1]\n    with row ≺ col\n    without col ≡ 0\n    fn score() → size ∴ row + col\n}\n",
    )
    .unwrap();
    fs::write(
        dir.join("src/main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./geom\" let geom\n\n@ public\nspace Local = geom.Grid<size 8> {\n    with col ≡ 1\n}\n\n@ public\nfn id_point(point<geom.Grid<size 8>> p) → point<geom.Grid<size 8>> {\n    return p\n}\n",
    )
    .unwrap();

    let config = Config::default()
        .with_target(radix_module::codegen::Target::HirFhir)
        .with_locale_pack(
            radix_module::locale::LocalePack::from_toml_path(
                radix_module::locale::workspace_locale_pack_path("en"),
            )
            .expect("en pack"),
        );
    let package = analyze_package(&config, &dir.join("src/main.fab"), &test_seams())
        .expect("multi-module space package must analyze");
    assert_eq!(package.nodes.len(), 2);

    for node in package.nodes.values() {
        let unit = &node.analysis;
        let rel = if node.is_entry {
            "src/main.fab"
        } else {
            "src/geom.fab"
        };
        let artifact = radix_module::hir::serialize::from_analyzed(unit, "", rel);

        let wire = radix_hir_fhir::encode_sexp(&artifact).expect("encode space sexp");
        let restored = radix_hir_fhir::decode_sexp(&wire).expect("decode space sexp");
        assert_eq!(restored.hir, unit.hir, "legacy sexp HIR mismatch for {rel}");
        assert_eq!(
            restored.types,
            unit.types.snapshot(),
            "legacy sexp types mismatch for {rel}"
        );

        let canon =
            radix_hir_fhir::encode_canonical_sexp(&artifact).expect("encode canonical space sexp");
        let canon_doc =
            radix_hir_fhir::decode_canonical_sexp(&canon).expect("decode canonical space sexp");
        assert_eq!(
            canon_doc.artifact.hir, unit.hir,
            "canonical HIR mismatch for {rel}"
        );
        assert_eq!(
            canon_doc.artifact.types,
            unit.types.snapshot(),
            "canonical types mismatch for {rel}"
        );

        let mut fmt2_artifact = artifact.clone();
        if !node.is_entry {
            assert!(
                fmt2_artifact.provider_units.is_empty(),
                "leaf module should have no carried provider units"
            );
        } else {
            fmt2_artifact.provider_units.clear();
        }
        fmt2_artifact
            .hir
            .items
            .retain(|item| !matches!(item.kind, radix_hir::HirItemKind::Import(_)));
        for item in &mut fmt2_artifact.hir.items {
            item.annotations.clear();
        }
        fmt2_artifact.resolver.namespace_exports.clear();
        fmt2_artifact.resolver.file_interfaces.clear();
        fmt2_artifact.resolver.used_namespaces.clear();
        fmt2_artifact.resolver.imported_nominal_types.clear();
        fmt2_artifact
            .resolver
            .ambiguous_imported_nominal_types
            .clear();
        fmt2_artifact.resolver.module_bindings.clear();
        let fmt2 =
            radix_hir_fhir::encode_format2_sexp(&fmt2_artifact).expect("encode format2 space");
        assert!(
            fmt2.contains("space-decl"),
            "format2 must serialize space-decl for {rel}: {fmt2}"
        );
        if node.is_entry {
            assert!(
                fmt2.contains("(point "),
                "format2 must serialize point<...> type for {rel}: {fmt2}"
            );
        }
    }
}
