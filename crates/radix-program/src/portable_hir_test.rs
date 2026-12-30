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

#[test]
fn space_imported_specializations_reload_domain_facts_and_track_edits() {
    use radix_hir::{HirItemKind, HirSpaceDecl};
    use radix_module::driver::AnalyzedModule;
    use radix_types::{DensePosition, SpaceCardinality, SpaceDomainSpec, Type};

    #[derive(Debug, PartialEq, Eq)]
    struct DomainFacts {
        shape: Vec<Option<u64>>,
        capacity: Option<u128>,
        cardinality: SpaceCardinality,
        mask: Vec<bool>,
        method_deps: Vec<(String, Vec<String>)>,
        predicate_debug: String,
    }

    fn collect_domain_facts(unit: &AnalyzedModule, spec: &SpaceDomainSpec) -> DomainFacts {
        let metrics = spec.metrics(&unit.types).expect("concrete space metrics");
        let cap = metrics
            .capacity
            .as_ref()
            .and_then(|n| n.to_u128())
            .expect("small concrete bounding capacity");
        let mut mask = Vec::with_capacity(usize::try_from(cap).expect("small test capacity"));
        for pos in 0..cap {
            let indices = spec
                .decode_dense_indices(DensePosition(pos), &unit.types)
                .expect("decode dense position");
            let coords = spec
                .decode_axis_indices(&indices, &unit.types)
                .expect("decode axis coordinates");
            let valid = spec
                .eval_predicate_with_types(&coords, &unit.types)
                .expect("evaluate predicate");
            mask.push(valid);
        }
        let method_deps = spec
            .methods
            .iter()
            .map(|m| {
                let deps = m
                    .axis_deps
                    .iter()
                    .map(|dep_id| {
                        let axis = spec
                            .axes
                            .iter()
                            .find(|a| a.def_id == *dep_id)
                            .expect("method axis_dep must match axis DefId");
                        unit.interner.resolve(axis.name).to_owned()
                    })
                    .collect();
                (unit.interner.resolve(m.name).to_owned(), deps)
            })
            .collect();
        DomainFacts {
            shape: metrics.shape,
            capacity: metrics.capacity.and_then(|n| n.to_u128()),
            cardinality: metrics.cardinality,
            mask,
            method_deps,
            predicate_debug: format!("{:?}", spec.predicate),
        }
    }

    fn find_space_decl<'a>(unit: &'a AnalyzedModule, name: &str) -> &'a HirSpaceDecl {
        unit.hir
            .items
            .iter()
            .find_map(|item| match &item.kind {
                HirItemKind::Space(space) if unit.interner.resolve(space.name) == name => {
                    Some(space)
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("missing space `{name}`"))
    }

    fn hir_method_dep_names(
        unit: &AnalyzedModule,
        decl: &HirSpaceDecl,
    ) -> Vec<(String, Vec<String>)> {
        decl.methods
            .iter()
            .map(|m| {
                let deps = m
                    .axis_deps
                    .iter()
                    .map(|dep_id| {
                        let axis = decl
                            .axes
                            .iter()
                            .find(|a| a.def_id == *dep_id)
                            .expect("HIR method axis_dep must match HIR axis DefId");
                        unit.interner.resolve(axis.name).to_owned()
                    })
                    .collect();
                (unit.interner.resolve(m.name).to_owned(), deps)
            })
            .collect()
    }

    fn inspect_accept_param_facts(unit: &mut AnalyzedModule) -> Vec<DomainFacts> {
        let param_tys: Vec<_> = {
            let func = unit
                .hir
                .items
                .iter()
                .find_map(|item| match &item.kind {
                    HirItemKind::Function(f) if unit.interner.resolve(f.name) == "accept" => {
                        Some(f)
                    }
                    _ => None,
                })
                .expect("missing `accept` function");
            func.params.iter().map(|p| p.ty).collect()
        };
        param_tys
            .into_iter()
            .map(|ty| {
                let Type::Point(space_ref) = unit.types.get(ty) else {
                    panic!(
                        "expected point<...> parameter type, got {:?}",
                        unit.types.get(ty)
                    );
                };
                let space_ref = space_ref.clone();
                let spec = unit
                    .types
                    .resolve_space_ref_domain(&space_ref)
                    .expect("resolve point<...> space domain")
                    .expect("concrete point<...> space domain");
                collect_domain_facts(unit, &spec)
            })
            .collect()
    }

    fn analyze_and_reload(
        dir: &Path,
        predicate_line: &str,
        both_body: &str,
    ) -> (
        AnalyzedModule,
        AnalyzedModule,
        AnalyzedModule,
        AnalyzedModule,
    ) {
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("faber.toml"),
            "[package]\nname = \"spaces-reload-facts\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
        )
        .unwrap();
        fs::write(
            dir.join("src/patch.fab"),
            format!(
                "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nspace Patch<size S> {{\n    axis size row ∈ 0 ‥ S\n    axis size col ∈ 0 ‥ S\n    {predicate_line}\n    fn row_only() → size ∴ row * 2\n    fn both() → size ∴ {both_body}\n}}\n"
            ),
        )
        .unwrap();
        fs::write(
            dir.join("src/main.fab"),
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"./patch\" let p\n\n@ public\nspace LargePatch = p.Patch<size 16>\n\n@ public\nspace SmallPatch = p.Patch<size 6>\n\n@ public\nspace RefinedSmall = p.Patch<size 6> {\n    with row ≽ 1\n}\n\n@ public\nfn accept(point<p.Patch<size 16>> a, point<p.Patch<size 6>> b, point<RefinedSmall> c) → point<p.Patch<size 16>> {\n    return a\n}\n\nmain {}\n",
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
            .expect("package with two imported space specializations must analyze");
        let entry_unit = package
            .nodes
            .values()
            .find(|n| n.is_entry)
            .expect("entry node")
            .analysis
            .clone();
        let patch_unit = package
            .nodes
            .values()
            .find(|n| !n.is_entry)
            .expect("provider node")
            .analysis
            .clone();

        let entry_wire = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
            &entry_unit,
            "",
            "src/main.fab",
        ))
        .expect("encode entry HIR");
        let reloaded_entry =
            radix_module::hir::artifact::load_hir_sexp(&entry_wire).expect("reload entry HIR");

        let patch_wire = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
            &patch_unit,
            "",
            "src/patch.fab",
        ))
        .expect("encode patch HIR");
        let reloaded_patch =
            radix_module::hir::artifact::load_hir_sexp(&patch_wire).expect("reload patch HIR");

        (entry_unit, reloaded_entry, patch_unit, reloaded_patch)
    }

    // 1. Baseline: two specializations (size 16 and size 6) + refined alias.
    let dir_base = temp_root("portable-hir-spaces-26-base");
    let (mut fresh_entry, mut reloaded_entry, fresh_patch, reloaded_patch) =
        analyze_and_reload(&dir_base, "with row ≺ col", "row + col");

    let fresh_params = inspect_accept_param_facts(&mut fresh_entry);
    let reloaded_params = inspect_accept_param_facts(&mut reloaded_entry);
    assert_eq!(
        reloaded_params, fresh_params,
        "reloaded domain facts for Patch<16>, Patch<6>, and RefinedSmall must match fresh compilation identically"
    );

    // Independent shapes, capacities, cardinalities, and membership masks for size 16 vs size 6.
    assert_eq!(reloaded_params[0].shape, vec![Some(16), Some(16)]);
    assert_eq!(reloaded_params[0].capacity, Some(256));
    assert_eq!(
        reloaded_params[0].cardinality,
        SpaceCardinality::Exact(120.into())
    );
    assert_eq!(reloaded_params[1].shape, vec![Some(6), Some(6)]);
    assert_eq!(reloaded_params[1].capacity, Some(36));
    assert_eq!(
        reloaded_params[1].cardinality,
        SpaceCardinality::Exact(15.into())
    );
    assert_eq!(reloaded_params[2].shape, vec![Some(6), Some(6)]);
    assert_eq!(reloaded_params[2].capacity, Some(36));
    assert_eq!(
        reloaded_params[2].cardinality,
        SpaceCardinality::Exact(10.into())
    );
    assert_ne!(reloaded_params[0].mask, reloaded_params[1].mask);
    assert_ne!(reloaded_params[1].mask, reloaded_params[2].mask);

    // Verify method dependencies preserved in both SpaceMethodSpec::axis_deps and HirSpaceMethod::axis_deps.
    let expected_deps = vec![
        ("row_only".to_owned(), vec!["row".to_owned()]),
        ("both".to_owned(), vec!["row".to_owned(), "col".to_owned()]),
    ];
    for facts in &reloaded_params {
        assert_eq!(facts.method_deps, expected_deps);
    }
    let fresh_patch_decl = find_space_decl(&fresh_patch, "Patch");
    let reloaded_patch_decl = find_space_decl(&reloaded_patch, "Patch");
    let fresh_hir_deps = hir_method_dep_names(&fresh_patch, fresh_patch_decl);
    let reloaded_hir_deps = hir_method_dep_names(&reloaded_patch, reloaded_patch_decl);
    assert_eq!(fresh_hir_deps, expected_deps);
    assert_eq!(reloaded_hir_deps, expected_deps);

    // Verify top-level derived/specialized space items in main also retain their TypeTable domains.
    let large_id = fresh_entry
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(s) if fresh_entry.interner.resolve(s.name) == "LargePatch" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("LargePatch def_id");
    let reloaded_large_id = reloaded_entry
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Space(s) if reloaded_entry.interner.resolve(s.name) == "LargePatch" => {
                Some(item.def_id)
            }
            _ => None,
        })
        .expect("reloaded LargePatch def_id");
    assert_eq!(
        collect_domain_facts(
            &reloaded_entry,
            reloaded_entry
                .types
                .space_domain(reloaded_large_id)
                .expect("reloaded LargePatch domain")
        ),
        collect_domain_facts(
            &fresh_entry,
            fresh_entry
                .types
                .space_domain(large_id)
                .expect("fresh LargePatch domain")
        )
    );

    // 2. Edit imported predicate: cardinality and membership mask change cleanly on both fresh and reload.
    let dir_pred = temp_root("portable-hir-spaces-26-pred-edit");
    let (mut fresh_pred_entry, mut reloaded_pred_entry, _, _) = analyze_and_reload(
        &dir_pred,
        "with row ≺ col\n    without row ≡ 0",
        "row + col",
    );
    let fresh_pred_params = inspect_accept_param_facts(&mut fresh_pred_entry);
    let reloaded_pred_params = inspect_accept_param_facts(&mut reloaded_pred_entry);
    assert_eq!(reloaded_pred_params, fresh_pred_params);
    assert_eq!(
        reloaded_pred_params[0].cardinality,
        SpaceCardinality::Exact(105.into())
    );
    assert_eq!(
        reloaded_pred_params[1].cardinality,
        SpaceCardinality::Exact(10.into())
    );
    assert_ne!(reloaded_pred_params[0].mask, reloaded_params[0].mask);
    assert_ne!(reloaded_pred_params[1].mask, reloaded_params[1].mask);

    // 3. Edit imported method body: `both` drops `row` dependency and narrows `axis_deps` to `[col]`.
    let dir_meth = temp_root("portable-hir-spaces-26-method-edit");
    let (mut fresh_meth_entry, mut reloaded_meth_entry, fresh_meth_patch, reloaded_meth_patch) =
        analyze_and_reload(&dir_meth, "with row ≺ col", "col + 1");
    let fresh_meth_params = inspect_accept_param_facts(&mut fresh_meth_entry);
    let reloaded_meth_params = inspect_accept_param_facts(&mut reloaded_meth_entry);
    assert_eq!(reloaded_meth_params, fresh_meth_params);
    let edited_deps = vec![
        ("row_only".to_owned(), vec!["row".to_owned()]),
        ("both".to_owned(), vec!["col".to_owned()]),
    ];
    assert_eq!(reloaded_meth_params[0].method_deps, edited_deps);
    assert_eq!(reloaded_meth_params[1].method_deps, edited_deps);
    let fresh_meth_decl = find_space_decl(&fresh_meth_patch, "Patch");
    let reloaded_meth_decl = find_space_decl(&reloaded_meth_patch, "Patch");
    let fresh_meth_hir_deps = hir_method_dep_names(&fresh_meth_patch, fresh_meth_decl);
    let reloaded_meth_hir_deps = hir_method_dep_names(&reloaded_meth_patch, reloaded_meth_decl);
    assert_eq!(reloaded_meth_hir_deps, fresh_meth_hir_deps);
    assert_eq!(reloaded_meth_hir_deps, edited_deps);
}

#[test]
fn imported_space_loop_destructures_in_provider_axis_order() {
    use radix_module::hir::visit::{HirVisitor, walk_expr, walk_program};
    use radix_module::hir::{HirExpression, HirExpressionKind, HirStatementKind};

    let dir = temp_root("imported-space-loop-order");
    fs::write(
        dir.join("geom.fab"),
        "@ public\nspace Grid {\n axis u32 row ∈ [2, 4]\n axis bool col ∈ [true, false]\n}\n",
    )
    .unwrap();
    fs::write(dir.join("main.fab"), "import from \"./geom\" let geom\nfn visit() → void {\n for from geom.Grid at [i, j] let [r, c] {\n  let u32 x ← r\n  let bool y ← c\n }\n}\n").unwrap();
    let config = Config::default().with_locale_pack(
        radix_module::locale::LocalePack::from_toml_path(
            radix_module::locale::workspace_locale_pack_path("en"),
        )
        .unwrap(),
    );
    let package = analyze_package(&config, &dir.join("main.fab"), &test_seams())
        .expect("imported space loop must analyze");
    let unit = &package
        .nodes
        .values()
        .find(|node| node.is_entry)
        .unwrap()
        .analysis;
    struct Fields(Vec<radix_module::lexer::Symbol>);
    impl HirVisitor for Fields {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::For { body, .. } = &expr.kind {
                for stmt in &body.statements {
                    if let HirStatementKind::Local(local) = &stmt.kind
                        && let Some(HirExpression {
                            kind: HirExpressionKind::Field(_, name),
                            ..
                        }) = &local.init
                    {
                        self.0.push(*name);
                    }
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut fields = Fields(Vec::new());
    walk_program(&mut fields, &unit.hir);
    let names: Vec<_> = fields
        .0
        .iter()
        .map(|name| unit.interner.resolve(*name))
        .collect();
    assert_eq!(names, ["row", "col"]);
    let pack = radix_module::locale::LocalePack::from_toml_path(
        radix_module::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let surface = radix_module::locale::KeywordSurface::new(&pack);
    let radix_module::Output::Faber(output) = radix_module::codegen::generate_from_analyzed(
        radix_module::codegen::Target::HirFaber,
        unit,
        &surface,
    )
    .expect("imported loop re-emits") else {
        panic!("expected Faber output")
    };
    assert!(
        output
            .code
            .contains("for from geom.Grid at [i, j] let [r, c]"),
        "{}",
        output.code
    );

    fs::write(dir.join("main.fab"), "import from \"./geom\" let geom\nfn identity(point<geom.Grid> p) → point<geom.Grid> { return p }\n").unwrap();
    let package = analyze_package(&config, &dir.join("main.fab"), &test_seams())
        .expect("imported point signature must analyze");
    let unit = &package
        .nodes
        .values()
        .find(|node| node.is_entry)
        .unwrap()
        .analysis;
    let pack = radix_module::locale::LocalePack::from_toml_path(
        radix_module::locale::workspace_locale_pack_path("en"),
    )
    .unwrap();
    let surface = radix_module::locale::KeywordSurface::new(&pack);
    let Err(error) = radix_module::codegen::generate_from_analyzed(
        radix_module::codegen::Target::HirRust,
        unit,
        &surface,
    ) else {
        panic!("imported point must be refused before source emission");
    };
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "space_loop_target_unsupported_not_yet")
    );
}
