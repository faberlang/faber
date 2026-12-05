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
        assert!(
            diagnostics.iter().any(|diagnostic| {
                diagnostic.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
                    && diagnostic.issue() == Some("portable_hir_source_required")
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
