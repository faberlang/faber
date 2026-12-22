//! Tests for test-unit classification, single-inventory accounting, and package-wide focus planning.

use std::path::{Path, PathBuf};

use radix_module::driver::Config;

use super::{SOLUM_SKIP_REASON, TestUnitKind, classify_and_plan_package_tests};
use crate::analyze::{analyze_package, analyze_package_for_tests_retaining_library_cache};
use crate::test_support::test_analysis_seams;

fn fixture_root(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/test-emission")
        .join(name)
}

fn rel(root: &Path, path: &Path) -> Result<String, String> {
    let stripped = path
        .strip_prefix(root)
        .map_err(|err| format!("outside root: {err}"))?;
    Ok(stripped
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/"))
}

#[test]
fn core_discovery_classifies_all_unit_kinds_and_preserves_edges() {
    let dir = fixture_root("core-discovery");
    let config = Config::default();
    let seams = test_analysis_seams();

    // Flag-off: ordinary production graph only; inline proba inside +++ faber stays intact.
    let prod = analyze_package(&config, &dir, &seams).expect("analyze core-discovery production");
    let prod_inline = prod
        .nodes
        .values()
        .find(|node| node.path.ends_with("inline_module.fab"))
        .expect("inline_module.fab in production graph");
    let prod_inline_tests = prod_inline
        .analysis
        .hir
        .items
        .iter()
        .filter(|item| {
            matches!(
                &item.kind,
                radix_module::hir::HirItemKind::Function(func) if func.test.is_some()
            )
        })
        .count();
    assert_eq!(
        prod_inline_tests, 1,
        "flag-off must keep inline proba items intact"
    );
    assert!(
        prod.nodes
            .values()
            .all(|node| !node.path.to_string_lossy().contains("::test")
                && node.path.extension().and_then(|ext| ext.to_str()) != Some("proba")),
        "flag-off must not include test sections or .proba files"
    );

    // Flag-on: full production graph + paired test sections + standalone test_file units.
    let (pkg, _cache) =
        analyze_package_for_tests_retaining_library_cache(&config, &dir, None, &seams)
            .expect("analyze core-discovery for tests");
    assert!(
        pkg.entry.is_none(),
        "entryless library must keep entry None"
    );
    let root = &pkg.spec.package_root;
    let plan = classify_and_plan_package_tests(&pkg, |p| rel(root, p), false, false)
        .expect("plan core-discovery tests");

    assert!(!plan.focused);
    assert_eq!(plan.focused_cases, 0);
    assert!(plan.focused_units.is_empty());

    // Every transport identity must be safe_path-valid with zero `::test` colons.
    for unit in &plan.units {
        assert!(
            !unit.source.contains(':'),
            "colon in source {}",
            unit.source
        );
        assert!(
            !unit.unit_id.contains(':'),
            "colon in unit_id {}",
            unit.unit_id
        );
        if let Some(owner) = &unit.owner {
            assert!(!owner.contains(':'), "colon in owner {owner}");
        }
    }

    // Paired section WITH @ public exports has owner AND actual self-import edge.
    let vault_sec = plan
        .units
        .iter()
        .find(|u| u.diagnostic_path == "src/vault.fab::test")
        .expect("vault test_section");
    assert_eq!(vault_sec.kind, TestUnitKind::TestSection);
    assert_eq!(vault_sec.owner.as_deref(), Some("src/vault.fab"));
    assert_eq!(vault_sec.source, "src/vault.__test__.fab");
    assert_eq!(vault_sec.unit_id, "src/vault.__test__.fab");
    assert_eq!(vault_sec.cases.len(), 1);
    let vault_id = pkg
        .nodes
        .iter()
        .find(|(_, n)| n.path.ends_with("vault.fab"))
        .map(|(id, _)| id.clone())
        .expect("vault module id");
    assert!(
        pkg.imports
            .local_edges(&vault_sec.module_id)
            .iter()
            .any(|(_, target)| target == &vault_id),
        "paired section with @ public exports must keep its self-import edge"
    );

    // Paired section WITHOUT @ public exports still has owner, with zero self-import edges.
    let no_exp_sec = plan
        .units
        .iter()
        .find(|u| u.diagnostic_path == "src/no_exports.fab::test")
        .expect("no_exports test_section");
    assert_eq!(no_exp_sec.kind, TestUnitKind::TestSection);
    assert_eq!(no_exp_sec.owner.as_deref(), Some("src/no_exports.fab"));
    assert_eq!(no_exp_sec.source, "src/no_exports.__test__.fab");
    assert!(
        pkg.imports.local_edges(&no_exp_sec.module_id).is_empty(),
        "paired section with zero @ public exports must preserve empty import edges"
    );
    assert_eq!(no_exp_sec.cases.len(), 1);

    // Test-only .fab file is classified as test_file with owner: None.
    let standalone = plan
        .units
        .iter()
        .find(|u| u.diagnostic_path == "src/standalone_only.fab::test")
        .expect("standalone_only test_file");
    assert_eq!(standalone.kind, TestUnitKind::TestFile);
    assert_eq!(standalone.owner, None);
    assert_eq!(standalone.source, "src/standalone_only.fab");
    assert_eq!(standalone.unit_id, "src/standalone_only.fab");
    assert_eq!(standalone.cases.len(), 1);

    // Standalone *.proba is classified as test_file with owner: None.
    let proba = plan
        .units
        .iter()
        .find(|u| u.diagnostic_path == "src/public_api.proba")
        .expect("public_api.proba test_file");
    assert_eq!(proba.kind, TestUnitKind::TestFile);
    assert_eq!(proba.owner, None);
    assert_eq!(proba.source, "src/public_api.proba");
    assert_eq!(proba.cases.len(), 1);

    // Inline proba in ordinary +++ faber module is classified as module and inventoried once.
    let inline = plan
        .units
        .iter()
        .find(|u| u.diagnostic_path == "src/inline_module.fab")
        .expect("inline_module.fab module");
    assert_eq!(inline.kind, TestUnitKind::Module);
    assert_eq!(inline.owner, None);
    assert_eq!(inline.cases.len(), 1);

    // Total single-inventory count: vault + no_exports + standalone_only + public_api + inline = 5.
    assert_eq!(plan.total_cases, 5);
}

#[test]
fn binary_only_package_retains_entry_section_and_proba() {
    let dir = fixture_root("binary-only");
    let config = Config::default();
    let (pkg, _cache) = analyze_package_for_tests_retaining_library_cache(
        &config,
        &dir,
        None,
        &test_analysis_seams(),
    )
    .expect("analyze binary-only for tests");
    let root = &pkg.spec.package_root;
    let plan = classify_and_plan_package_tests(&pkg, |p| rel(root, p), false, false)
        .expect("plan binary-only tests");

    let entry_id = pkg.entry.as_ref().expect("binary-only entry");
    let entry_unit = plan.unit_for(entry_id).expect("entry unit plan");
    assert_eq!(entry_unit.kind, TestUnitKind::Module);
    assert_eq!(entry_unit.source, "src/main.fab");

    let main_sec = plan
        .units
        .iter()
        .find(|u| u.diagnostic_path == "src/main.fab::test")
        .expect("main test_section");
    assert_eq!(main_sec.kind, TestUnitKind::TestSection);
    assert_eq!(main_sec.owner.as_deref(), Some("src/main.fab"));
    assert!(pkg.imports.local_edges(&main_sec.module_id).is_empty());

    let proba = plan
        .units
        .iter()
        .find(|u| u.diagnostic_path == "src/cli_smoke.proba")
        .expect("cli_smoke.proba");
    assert_eq!(proba.kind, TestUnitKind::TestFile);
    assert_eq!(proba.owner, None);
    assert_eq!(plan.total_cases, 2);
}

#[test]
fn package_wide_focus_applies_across_multiple_modules() {
    let dir = fixture_root("focus-only");
    let config = Config::default();
    let (pkg, _cache) = analyze_package_for_tests_retaining_library_cache(
        &config,
        &dir,
        None,
        &test_analysis_seams(),
    )
    .expect("analyze focus-only for tests");
    let root = &pkg.spec.package_root;

    let plan = classify_and_plan_package_tests(&pkg, |p| rel(root, p), false, false)
        .expect("plan focus-only tests");
    assert!(plan.focused);
    assert_eq!(plan.total_cases, 3);
    assert_eq!(plan.focused_cases, 1);
    assert_eq!(plan.focused_units, vec!["src/alpha.fab".to_owned()]);

    let alpha = plan
        .units
        .iter()
        .find(|u| u.source == "src/alpha.fab")
        .expect("alpha unit");
    assert_eq!(alpha.kind, TestUnitKind::TestFile);
    assert_eq!(alpha.cases.len(), 2);
    assert!(alpha.cases[0].only && alpha.cases[0].selected && alpha.cases[0].skip_reason.is_none());
    assert!(
        !alpha.cases[1].only
            && !alpha.cases[1].selected
            && alpha.cases[1].skip_reason.as_deref() == Some(SOLUM_SKIP_REASON)
    );

    let beta = plan
        .units
        .iter()
        .find(|u| u.source == "src/beta.fab")
        .expect("beta unit");
    assert_eq!(beta.kind, TestUnitKind::TestFile);
    assert_eq!(beta.cases.len(), 1);
    assert!(
        !beta.cases[0].only
            && !beta.cases[0].selected
            && beta.cases[0].skip_reason.as_deref() == Some(SOLUM_SKIP_REASON)
    );

    // forbid_only suppresses automatic activation from source `only` marks.
    let unforb = classify_and_plan_package_tests(&pkg, |p| rel(root, p), false, true)
        .expect("plan focus-only with forbid_only");
    assert!(!unforb.focused);
    assert_eq!(unforb.focused_cases, 1);
    assert_eq!(unforb.focused_units, vec!["src/alpha.fab".to_owned()]);
    assert!(
        unforb
            .units
            .iter()
            .flat_map(|u| &u.cases)
            .all(|c| c.selected && c.skip_reason.is_none())
    );
}

#[test]
fn zero_test_roots_and_explicit_focus_succeed_cleanly() {
    let dir = tempfile::tempdir().expect("create tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("create src");
    std::fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"zerotests\"\nversion = \"0.1.0\"\n[library]\nprovider = \"zerotests\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    std::fs::write(
        dir.path().join("src/math.fab"),
        "@ public\nfn add(signed a, signed b) → signed { return a + b }\n",
    )
    .expect("write math.fab");

    let (pkg, _cache) = analyze_package_for_tests_retaining_library_cache(
        &Config::default(),
        dir.path(),
        None,
        &test_analysis_seams(),
    )
    .expect("analyze zero-test library");
    let root = &pkg.spec.package_root;
    let plan = classify_and_plan_package_tests(&pkg, |p| rel(root, p), false, false)
        .expect("plan zero-test library");
    assert!(pkg.roots.is_empty());
    assert!(!plan.has_test_units());
    assert_eq!(plan.total_cases, 0);
    assert!(!plan.focused);
    assert!(plan.focused_units.is_empty());

    let explicit = classify_and_plan_package_tests(&pkg, |p| rel(root, p), true, false)
        .expect("plan explicit focus on zero-test library");
    assert!(explicit.focused);
    assert_eq!(explicit.focused_cases, 0);
    assert!(explicit.focused_units.is_empty());
}

#[test]
fn test_section_source_disambiguates_against_existing_dunder_test_file() {
    let dir = tempfile::tempdir().expect("create tempdir");
    std::fs::create_dir_all(dir.path().join("src")).expect("create src");
    std::fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"dunder\"\nversion = \"0.1.0\"\n[library]\nprovider = \"dunder\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"clif\"]\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    std::fs::write(
        dir.path().join("src/foo.fab"),
        "@ public\nfn one() → signed { return 1 }\n\n+++ faber test\ndescribe \"foo\" {\n    test \"one\" { assert one() ≡ 1 }\n}\n",
    )
    .expect("write foo.fab");
    std::fs::write(
        dir.path().join("src/foo.__test__.fab"),
        "@ public\nfn two() → signed { return 2 }\n",
    )
    .expect("write colliding foo.__test__.fab");

    let (pkg, _cache) = analyze_package_for_tests_retaining_library_cache(
        &Config::default(),
        dir.path(),
        None,
        &test_analysis_seams(),
    )
    .expect("analyze colliding package");
    let root = &pkg.spec.package_root;
    let plan = classify_and_plan_package_tests(&pkg, |p| rel(root, p), false, false)
        .expect("plan colliding package");

    let real_collision = plan
        .units
        .iter()
        .find(|u| u.diagnostic_path == "src/foo.__test__.fab")
        .expect("real foo.__test__.fab");
    assert_eq!(real_collision.kind, TestUnitKind::Module);
    assert_eq!(real_collision.source, "src/foo.__test__.fab");

    let section = plan
        .units
        .iter()
        .find(|u| u.diagnostic_path == "src/foo.fab::test")
        .expect("foo.fab test section");
    assert_eq!(section.kind, TestUnitKind::TestSection);
    assert_eq!(section.owner.as_deref(), Some("src/foo.fab"));
    assert_eq!(section.source, "src/foo.__test__-2.fab");
    assert_eq!(section.unit_id, "src/foo.__test__-2.fab");
}
