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
        "+++ faber\n@ public\nfn item_value() → int {{ return 1 }}\n\nmain {{ print item_value() }}\n\n+++ faber test\ntest \"t\" {{}}\n\n+++ sexp hir sha256:{digest}\n(not-an-artifact)\n"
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
        "fn square(int x) → int { return x * x }\nmain { square(7) }\n",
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

#[cfg(all(feature = "hir-fhir", feature = "hir-rust", feature = "mir-clif"))]
#[test]
fn portable_hir_package_loads_source_less_standalone_and_checks_integrity() {
    use radix_module::codegen::Target;
    use radix_module::driver::{
        AnalyzeRequest, Session, analyze_source_forced, portable_hir_payload_digest,
    };
    let dir = temp_root("portable-hir-source-less-entry");
    let entry = dir.join("main.fab");
    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let source = "fn square(int x) → int { return x * x }\nmain { print square(7) }\n";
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
    for target in [Target::HirRust, Target::MirClif] {
        let config = Config::default().with_target(target);
        let package = analyze_package(&config, &entry, &test_seams())
            .expect("load and admit source-less entry");
        let unit = &package.entry_node().unwrap().analysis;
        assert!(unit.hir.entry.is_some());
        if target == Target::HirRust {
            let output = radix_module::driver::compile_analyzed(
                &Session::new(config),
                "main.fab",
                "",
                unit.clone(),
            );
            assert!(matches!(output.output, Some(radix_module::Output::Rust(_))));
        } else {
            radix_module::mir::lower_analyzed_unit(
                unit.application_view(),
                radix_module::mir::MirLoweringOptions::default(),
            )
            .expect("lower source-less entry to MIR");
            crate::mir::check_package_scena_route(
                &config,
                &entry,
                &crate::test_support::test_mir_seams(),
            )
            .expect("package MIR route accepts source-less entry");
        }
        assert!(
            analyze_package_forced_source(
                &Config::default().with_target(target),
                &entry,
                &test_seams()
            )
            .is_err()
        );
    }
    // A public declaration needs an export inventory, so it cannot be
    // silently represented by the empty standalone discovery graph.
    let public = analyze_source_forced(
        &neutral,
        "main.fab",
        "@ public\nfn value() → int { return 1 }\nmain {}\n",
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
            &Config::default().with_target(Target::HirRust),
            &entry,
            &test_seams()
        )
        .is_ok()
    );
    assert!(analyze_package_forced_source(&Config::default(), &entry, &test_seams()).is_err());

    let with_metadata = format!("+++ toml\nlocale = \"en\"\nedition = \"balbus\"\n\n{document}");
    fs::write(&entry, &with_metadata).unwrap();
    let package = analyze_package(
        &Config::default().with_target(Target::HirRust),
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
    // cannot be consumed by the Rust target, even without provider files.
    let source = "import python \"math\" m\nmain { print m.pi }\n";
    let native =
        analyze_source_forced(&neutral, "main.fab", source, AnalyzeRequest::default()).unwrap();
    let native = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
        &native, "", "main.fab",
    ))
    .unwrap();
    fs::write(&entry, format!("+++ sexp hir\n{native}")).unwrap();
    let direct = radix_module::driver::analyze_source(
        &Session::new(Config::default().with_target(Target::HirRust)),
        "main.fab",
        &format!("+++ sexp hir\n{native}"),
        AnalyzeRequest::default(),
    )
    .err()
    .expect("target admission must reject native Python import");
    let Err(package_errors) = analyze_package(
        &Config::default().with_target(Target::HirRust),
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

#[cfg(all(feature = "hir-fhir", feature = "hir-rust", feature = "mir-clif"))]
#[test]
fn portable_hir_carried_provider_rejects_real_node_identity_collision() {
    use radix_module::codegen::Target;
    use radix_module::driver::{Session, portable_hir_payload_digest};

    let dir = temp_root("portable-hir-collision");
    let entry = dir.join("main.fab");
    fs::write(
        dir.join("inner.fab"),
        "@ public\nfn base() → int { return 20 }\n",
    )
    .unwrap();
    fs::write(
        dir.join("outer.fab"),
        "import from \"./inner\" inner\n@ public\nfn answer() → int { return inner.base() + 22 }\n",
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
    let rust_config = Config::default().with_target(Target::HirRust);
    // Directory discovery currently refuses source-less entries before expansion,
    // including when a real sibling has the carried provider's identity.
    fs::write(&entry, &document).unwrap();
    fs::write(
        dir.join("outer.fab"),
        "@ public\nfn answer() → int { return 99 }\n",
    )
    .unwrap();
    let errors = match analyze_package(&rust_config, &dir, &test_seams()) {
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
    let errors = match analyze_package(&rust_config, &outer_entry, &test_seams()) {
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
    let errors = match analyze_package(&rust_config, &inner_entry, &test_seams()) {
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

#[cfg(all(feature = "hir-fhir", feature = "hir-rust", feature = "mir-clif"))]
#[test]
fn portable_hir_package_loads_carried_providers_into_hir_and_mir_without_source() {
    use radix_module::codegen::Target;
    use radix_module::driver::{Session, portable_hir_payload_digest};

    let dir = temp_root("portable-hir-carried-providers");
    let entry = dir.join("main.fab");
    fs::write(
        dir.join("inner.fab"),
        "@ public\nfn base() → int { return 20 }\n",
    )
    .unwrap();
    fs::write(
        dir.join("outer.fab"),
        "import from \"./inner\" inner\n@ public\nfn answer() → int { return inner.base() + 22 }\n",
    )
    .unwrap();
    let source = "import from \"./outer\" outer\nmain { print outer.answer() }\n";
    fs::write(&entry, source).unwrap();

    let neutral = Session::new(Config::default().with_target(Target::HirFhir));
    let original = radix_module::program::analyze_prepared_program_path(&neutral, &entry, source)
        .expect("analyze nested providers");
    let payload = radix_hir_fhir::encode_sexp(&radix_module::hir::serialize::from_analyzed(
        &original, "", "main.fab",
    ))
    .unwrap();
    let digest = portable_hir_payload_digest(&payload);
    let document = format!("+++ toml\nlocale = \"en\"\n\n+++ sexp hir sha256:{digest}\n{payload}");

    // Delete every provider source file before loading the IR-only entry.
    fs::remove_file(dir.join("inner.fab")).unwrap();
    fs::remove_file(dir.join("outer.fab")).unwrap();
    fs::write(&entry, &document).unwrap();

    // 1. HIR target (Rust): carried providers survive package analysis into emission.
    let rust_config = Config::default().with_target(Target::HirRust);
    let rust_package = analyze_package(&rust_config, &entry, &test_seams())
        .expect("package analysis admits IR-only entry with carried providers");
    // Original three units plus the reserved console and its carried Norma dependencies.
    assert_eq!(rust_package.nodes.len(), 7);
    let links = rust_package.carried_links.as_ref().unwrap();
    let entry_path = &rust_package.entry_node().unwrap().path;
    assert!(links[entry_path].contains_key(radix_module::semantic::deprecated_io::CONSOLE));
    let entry_node = rust_package.entry_node().expect("entry node");
    let outer = entry_node
        .analysis
        .provider_units
        .get("./outer")
        .expect("outer carried provider survived")
        .lock_unit()
        .unwrap();
    assert!(outer.nested.get("./inner").is_some());
    drop(outer);
    let rust_output = radix_module::driver::compile_analyzed(
        &Session::new(rust_config),
        "main.fab",
        "",
        entry_node.analysis.clone(),
    );
    assert!(
        matches!(rust_output.output, Some(radix_module::Output::Rust(_))),
        "Rust emission over carried providers must succeed: {:?}",
        rust_output.diagnostics
    );

    // 2. MIR target (Cranelift): linked package MIR succeeds with zero provider source on disk.
    let clif_config = Config::default().with_target(Target::MirClif);
    crate::mir::check_package_scena_route(
        &clif_config,
        &entry,
        &crate::test_support::test_mir_seams(),
    )
    .expect("package MIR route links and validates carried providers");
    let fn_count = crate::mir::with_interpreted_lowered_package_mir(
        &clif_config,
        &entry,
        &crate::test_support::test_mir_seams(),
        |lowered| lowered.validated.program().functions.len(),
    )
    .expect("interpreted package MIR lowering links carried providers");
    assert!(
        fn_count >= 2,
        "linked MIR must contain carried provider functions (got {fn_count})"
    );

    // 3. Forced-source analysis still rejects IR-only input.
    assert!(analyze_package_forced_source(&clif_config, &entry, &test_seams()).is_err());

    fs::remove_dir_all(dir).unwrap();

    // 4. The checked-in behavior corpus case loads and validates on the MIR route.
    let corpus_case = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/portable-hir-carried-provider/main.fab");
    let corpus_pkg = analyze_package(&clif_config, &corpus_case, &test_seams())
        .expect("checked-in portable-hir-carried-provider corpus case must analyze");
    assert_eq!(corpus_pkg.nodes.len(), 3);
    crate::mir::check_package_scena_route(
        &clif_config,
        &corpus_case,
        &crate::test_support::test_mir_seams(),
    )
    .expect("checked-in portable-hir-carried-provider corpus case must link on MIR route");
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
    let body = "fn square(int x) → int { return x * x }\nmain { square(7) }\n";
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
