//! Transport envelope tests for test-aware package assembly (`#828`).

use std::path::{Path, PathBuf};

use radix_hir_fhir::emitter_package::EmitterPackage;

use crate::commands::emitter_package::{
    PackageHirLayout, PackageProviderCarriage, TestEmissionPlanOptions, prepare, prepare_for_tests,
};

fn fixture_root(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/test-emission")
        .join(name)
}

#[cfg(feature = "hir-fhir")]
#[test]
fn flag_off_preserves_legacy_envelope_and_inline_proba_items() {
    let dir = fixture_root("core-discovery");
    let transport = prepare(
        dir.to_str().unwrap(),
        None,
        true,
        false,
        false,
        None,
        None,
        None,
        true,
        "test",
        false,
    )
    .unwrap();
    let json_bytes = std::fs::read(transport.path().join("package.json")).unwrap();
    let raw: serde_json::Value = serde_json::from_slice(&json_bytes).unwrap();

    // Flag-off must omit test_focus and per-module kind/owner/unit_id fields.
    assert!(raw.get("test_focus").is_none());
    let modules = raw["modules"].as_array().unwrap();
    for module in modules {
        assert!(module.get("kind").is_none());
        assert!(module.get("owner").is_none());
        assert!(module.get("unit_id").is_none());
        let source = module["source"].as_str().unwrap();
        assert!(!source.ends_with(".proba"));
        assert!(!source.contains("::test"));
    }

    // Inline proba test inside inline_module.fab remains intact in the emitted HIR.
    let inline_mod = modules
        .iter()
        .find(|m| m["source"] == "src/inline_module.fab")
        .unwrap();
    let doc_text = std::fs::read_to_string(
        transport
            .path()
            .join(inline_mod["document"].as_str().unwrap()),
    )
    .unwrap();
    let split = radix::module::driver::split_frontmatter(&doc_text).unwrap();
    let artifact = radix_hir_fhir::decode_sexp(split.hir_section().unwrap().content).unwrap();
    let inline_tests = artifact
        .hir
        .items
        .iter()
        .filter(|item| {
            matches!(
                &item.kind,
                radix::module::hir::HirItemKind::Function(func) if func.test.is_some()
            )
        })
        .count();
    assert_eq!(inline_tests, 1);
}

#[cfg(feature = "hir-fhir")]
#[test]
fn core_discovery_envelope_validates_with_safe_ids_and_single_inventory() {
    let dir = fixture_root("core-discovery");
    let (transport, plan) = prepare_for_tests(
        dir.to_str().unwrap(),
        None,
        true,
        false,
        false,
        None,
        None,
        None,
        true,
        "test",
        false,
        PackageProviderCarriage::Full,
        PackageHirLayout::Pretty,
        TestEmissionPlanOptions::default(),
    )
    .unwrap();

    let raw_bytes = std::fs::read(transport.path().join("package.json")).unwrap();
    let raw_text = std::str::from_utf8(&raw_bytes).unwrap();
    assert!(
        !raw_text.contains("::test"),
        "transport package.json must never contain `::test`: {raw_text}"
    );
    let envelope: EmitterPackage = serde_json::from_slice(&raw_bytes).unwrap();
    envelope.validate().unwrap();
    assert_eq!(envelope.entry, None);

    // Every unit document loads cleanly via the HIR package loader.
    let loaded = radix_hir_fhir::emitter_package::load_units(&envelope, |name| {
        std::fs::read_to_string(transport.path().join(name)).map_err(|err| err.to_string())
    })
    .unwrap();
    assert_eq!(loaded.len(), envelope.modules.len());

    // Single-inventory check: HIR test count across all loaded documents matches plan.total_cases.
    let hir_test_count: usize = loaded
        .iter()
        .map(|unit| {
            unit.artifact
                .hir
                .items
                .iter()
                .filter(|item| {
                    matches!(
                        &item.kind,
                        radix::module::hir::HirItemKind::Function(func) if func.test.is_some()
                    )
                })
                .count()
        })
        .sum();
    assert_eq!(hir_test_count, plan.total_cases);
    assert_eq!(plan.total_cases, 5);

    let vault_sec = envelope
        .modules
        .iter()
        .find(|m| m.source == "src/vault.__test__.fab")
        .unwrap();
    assert_eq!(vault_sec.kind, "test_section");
    assert_eq!(vault_sec.owner.as_deref(), Some("src/vault.fab"));
    assert_eq!(vault_sec.effective_unit_id(), "src/vault.__test__.fab");
    assert!(
        vault_sec
            .imports
            .iter()
            .any(|edge| edge.source == "src/vault.fab"),
        "paired section with @ public exports retains self-import"
    );

    let no_exp_sec = envelope
        .modules
        .iter()
        .find(|m| m.source == "src/no_exports.__test__.fab")
        .unwrap();
    assert_eq!(no_exp_sec.kind, "test_section");
    assert_eq!(no_exp_sec.owner.as_deref(), Some("src/no_exports.fab"));
    assert!(no_exp_sec.imports.is_empty());

    let standalone = envelope
        .modules
        .iter()
        .find(|m| m.source == "src/standalone_only.fab")
        .unwrap();
    assert_eq!(standalone.kind, "test_file");
    assert_eq!(standalone.owner, None);

    let proba = envelope
        .modules
        .iter()
        .find(|m| m.source == "src/public_api.proba")
        .unwrap();
    assert_eq!(proba.kind, "test_file");
    assert_eq!(proba.owner, None);

    let tf = envelope.test_focus.as_ref().unwrap();
    assert!(!tf.focused);
    assert_eq!(tf.total_cases, 5);
    assert_eq!(tf.focused_cases, 0);
    assert!(tf.focused_units.is_empty());

    // Diagnostic spelling preserves ::test separately from transport identities.
    let diag_vault = plan
        .units
        .iter()
        .find(|u| u.source == "src/vault.__test__.fab")
        .unwrap();
    assert_eq!(diag_vault.diagnostic_path, "src/vault.fab::test");
}

#[cfg(feature = "hir-fhir")]
#[test]
fn binary_only_and_test_only_inputs_produce_valid_envelopes() {
    let bin_dir = fixture_root("binary-only");
    let (bin_transport, bin_plan) = prepare_for_tests(
        bin_dir.to_str().unwrap(),
        None,
        true,
        false,
        false,
        None,
        None,
        None,
        false,
        "test",
        false,
        PackageProviderCarriage::OmitLocalDocuments,
        PackageHirLayout::Pretty,
        TestEmissionPlanOptions::default(),
    )
    .unwrap();
    let bin_env: EmitterPackage =
        serde_json::from_slice(&std::fs::read(bin_transport.path().join("package.json")).unwrap())
            .unwrap();
    bin_env.validate().unwrap();
    assert_eq!(bin_env.entry.as_deref(), Some("src/main.fab"));
    assert_eq!(bin_plan.total_cases, 2);

    // Standalone *.proba input requires entryless support and yields entry: None.
    let proba_input = bin_dir.join("src/cli_smoke.proba");
    let (proba_transport, proba_plan) = prepare_for_tests(
        proba_input.to_str().unwrap(),
        None,
        true,
        false,
        false,
        None,
        None,
        None,
        true,
        "test",
        false,
        PackageProviderCarriage::Full,
        PackageHirLayout::Pretty,
        TestEmissionPlanOptions::default(),
    )
    .unwrap();
    let proba_env: EmitterPackage = serde_json::from_slice(
        &std::fs::read(proba_transport.path().join("package.json")).unwrap(),
    )
    .unwrap();
    proba_env.validate().unwrap();
    assert_eq!(proba_env.entry, None);
    assert_eq!(proba_plan.total_cases, 1);

    // Standalone test-only .fab input (no manifest) produces entry: None and kind: test_file.
    let solo_dir = tempfile::tempdir().unwrap();
    let solo_file = solo_dir.path().join("standalone_only.fab");
    std::fs::write(
        &solo_file,
        "+++ faber test\ndescribe \"solo\" {\n    test \"ok\" { assert 2 * 3 ≡ 6 }\n}\n",
    )
    .unwrap();
    let (only_transport, only_plan) = prepare_for_tests(
        solo_file.to_str().unwrap(),
        None,
        true,
        false,
        false,
        None,
        None,
        None,
        true,
        "test",
        false,
        PackageProviderCarriage::Full,
        PackageHirLayout::Pretty,
        TestEmissionPlanOptions::default(),
    )
    .unwrap();
    let only_env: EmitterPackage =
        serde_json::from_slice(&std::fs::read(only_transport.path().join("package.json")).unwrap())
            .unwrap();
    only_env.validate().unwrap();
    assert_eq!(only_env.entry, None);
    assert_eq!(only_env.modules.len(), 1);
    assert_eq!(only_env.modules[0].kind, "test_file");
    assert_eq!(only_env.modules[0].owner, None);
    assert_eq!(only_plan.total_cases, 1);

    // Without allow_entryless, test-only inputs fail closed.
    assert!(
        prepare_for_tests(
            solo_file.to_str().unwrap(),
            None,
            true,
            false,
            false,
            None,
            None,
            None,
            false,
            "test",
            false,
            PackageProviderCarriage::Full,
            PackageHirLayout::Pretty,
            TestEmissionPlanOptions::default(),
        )
        .is_err()
    );
}

#[cfg(feature = "hir-fhir")]
#[test]
fn focus_only_envelope_matches_proba_inventory_and_solum_focus() {
    let dir = fixture_root("focus-only");
    let (transport, plan) = prepare_for_tests(
        dir.to_str().unwrap(),
        None,
        true,
        false,
        false,
        None,
        None,
        None,
        true,
        "test",
        false,
        PackageProviderCarriage::Full,
        PackageHirLayout::Pretty,
        TestEmissionPlanOptions::default(),
    )
    .unwrap();
    let envelope: EmitterPackage =
        serde_json::from_slice(&std::fs::read(transport.path().join("package.json")).unwrap())
            .unwrap();
    envelope.validate().unwrap();
    let tf = envelope.test_focus.as_ref().unwrap();
    assert!(tf.focused);
    assert_eq!(tf.total_cases, 3);
    assert_eq!(tf.focused_cases, 1);
    assert_eq!(tf.focused_units, vec!["src/alpha.fab".to_owned()]);

    // Cross-check against proba's own inventory_cases + has_solum_cases.
    let loaded = radix_hir_fhir::emitter_package::load_units(&envelope, |name| {
        std::fs::read_to_string(transport.path().join(name)).map_err(|err| err.to_string())
    })
    .unwrap();
    let mut all_cases = Vec::new();
    for unit in &loaded {
        all_cases.extend(proba::inventory_cases(&unit.artifact.hir, &unit.interner));
    }
    assert_eq!(all_cases.len(), plan.total_cases);
    assert_eq!(proba::has_solum_cases(&all_cases), plan.focused);
}
