//! Unit tests for reusing preflight package analysis during package preparation (#319).
#![cfg(feature = "hir-fhir")]

use super::*;
use crate::commands::emitter_package::{
    AnalyzedPreflightPackage, LocaleLoaderKind, PackageHirLayout, PackageProviderCarriage,
    PreflightPackageConfigKey, package_analysis_config, prepare_with_options,
    prepare_with_options_and_preflight,
};
use std::collections::BTreeMap;

fn read_transport_snapshot(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut files = BTreeMap::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().to_str().unwrap().to_owned();
        let bytes = std::fs::read(entry.path()).unwrap();
        files.insert(name, bytes);
    }
    files
}

fn write_diamond_package(root: &Path, manifest_extra: &str) {
    let src = root.join("src");
    std::fs::create_dir_all(&src).unwrap();
    std::fs::write(
        root.join("faber.toml"),
        format!(
            "[package]\nname = \"reuse\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n{manifest_extra}"
        ),
    )
    .unwrap();
    std::fs::write(
        src.join("shared.fab"),
        "+++\nlocale = \"en\"\n+++\n\n@ public\nfn base() → signed { return 2 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("left.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" shared\n@ public\nfn left_val() → signed { return shared.base() + 1 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("right.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./shared\" shared\n@ public\nfn right_val() → signed { return shared.base() + 3 }\n",
    )
    .unwrap();
    std::fs::write(
        src.join("main.fab"),
        "+++\nlocale = \"en\"\n+++\n\nimport from \"./left\" left\nimport from \"./right\" right\nmain { let signed total ← left.left_val() + right.right_val() }\n",
    )
    .unwrap();
}

fn run_preflight_analysis(
    input: &Path,
    config: &radix::module::Config,
    loader: LocaleLoaderKind,
    forced_source: bool,
) -> AnalyzedPreflightPackage {
    let key = PreflightPackageConfigKey::from_config(input, config, loader, forced_source);
    let (package, library_cache) = phase_counts::measure_preflight(|| {
        radix::program::analyze::analyze_package_retaining_library_cache(
            config,
            input,
            &faber_cli::package::faber_analysis_seams(),
        )
    })
    .unwrap();
    AnalyzedPreflightPackage::new(key, package, library_cache)
}

#[test]
fn matching_preflight_skips_prepare_analysis_and_matches_transport_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    write_diamond_package(&pkg, "[check]\ncomplexity-budget = 8\n");
    let abs_pkg = faber_cli::package::absolutize_path(&pkg);

    let (baseline_dir, baseline_report) = phase_counts::capture("emit", "wasm", || {
        prepare_with_options(
            abs_pkg.to_str().unwrap(),
            None,
            true,
            false,
            false,
            None,
            None,
            None,
            false,
            "wasm",
            false,
            PackageProviderCarriage::Full,
            PackageHirLayout::Pretty,
        )
        .unwrap()
    });
    assert_eq!(baseline_report.preflight.analyses, 0);
    assert_eq!(baseline_report.prepare.analyses, 1);
    assert_eq!(baseline_report.prepare.modules_analyzed, 4);

    let (reused_dir, reused_report) = phase_counts::capture("emit", "wasm", || {
        let config = package_analysis_config(&abs_pkg, None);
        let preflight =
            run_preflight_analysis(&abs_pkg, &config, LocaleLoaderKind::EmbeddedProduct, false);
        prepare_with_options_and_preflight(
            abs_pkg.to_str().unwrap(),
            None,
            true,
            false,
            false,
            None,
            None,
            None,
            false,
            "wasm",
            false,
            PackageProviderCarriage::Full,
            PackageHirLayout::Pretty,
            Some(preflight),
        )
        .unwrap()
    });

    assert_eq!(reused_report.preflight.analyses, 1);
    assert_eq!(reused_report.preflight.modules_analyzed, 4);
    assert_eq!(reused_report.prepare.analyses, 0);
    assert_eq!(reused_report.prepare.modules_analyzed, 0);
    assert_eq!(reused_report.prepare.provider_units_minted, 0);
    assert_eq!(
        reused_report.prepare.hir_snapshots_encoded,
        baseline_report.prepare.hir_snapshots_encoded
    );
    assert_eq!(
        read_transport_snapshot(reused_dir.path()),
        read_transport_snapshot(baseline_dir.path()),
        "reused preflight transport bytes must match uncached prepare bytes"
    );
}

#[test]
fn differing_config_falls_back_to_prepare_analysis() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    write_diamond_package(&pkg, "[check]\ncomplexity-budget = 8\n");
    let abs_pkg = faber_cli::package::absolutize_path(&pkg);

    let base = package_analysis_config(&abs_pkg, None);
    let mismatches = [
        (
            "complexity_budget",
            base.clone().with_complexity_budget(99),
            LocaleLoaderKind::EmbeddedProduct,
            false,
        ),
        (
            "kernel_complexity_budget",
            base.clone().with_kernel_complexity_budget(99),
            LocaleLoaderKind::EmbeddedProduct,
            false,
        ),
        (
            "header_comment_budget",
            base.clone().with_header_comment_budget(99),
            LocaleLoaderKind::EmbeddedProduct,
            false,
        ),
        (
            "library_home",
            base.clone().with_library_home(dir.path().join("other-lib")),
            LocaleLoaderKind::EmbeddedProduct,
            false,
        ),
        (
            "library_home_managed",
            {
                let mut cfg = base.clone();
                cfg.library_home_managed = true;
                cfg
            },
            LocaleLoaderKind::EmbeddedProduct,
            false,
        ),
        (
            "target",
            base.clone()
                .with_target(radix::module::codegen::Target::HirRust),
            LocaleLoaderKind::EmbeddedProduct,
            false,
        ),
        (
            "diagnostic_policy",
            base.clone()
                .with_diagnostic_policy(radix::module::driver::DiagnosticPolicy::deny_warnings()),
            LocaleLoaderKind::EmbeddedProduct,
            false,
        ),
        (
            "locale_loader_other",
            base.clone(),
            LocaleLoaderKind::Other,
            false,
        ),
        (
            "forced_source",
            base.clone(),
            LocaleLoaderKind::EmbeddedProduct,
            true,
        ),
        (
            "explicit_locale_pack",
            base.clone().with_locale_pack(
                faber_cli::package::embedded_conversion_locale_pack("en").unwrap(),
            ),
            LocaleLoaderKind::EmbeddedProduct,
            false,
        ),
    ];

    for (label, mismatched_config, loader, forced_source) in mismatches {
        let (_, report) = phase_counts::capture("emit", "wasm", || {
            let key = PreflightPackageConfigKey::from_config(
                &abs_pkg,
                &mismatched_config,
                loader,
                forced_source,
            );
            let (package, library_cache) = phase_counts::measure_preflight(|| {
                radix::program::analyze::analyze_package_retaining_library_cache(
                    &base,
                    &abs_pkg,
                    &faber_cli::package::faber_analysis_seams(),
                )
            })
            .unwrap();
            let preflight = AnalyzedPreflightPackage::new(key, package, library_cache);
            prepare_with_options_and_preflight(
                abs_pkg.to_str().unwrap(),
                None,
                true,
                false,
                false,
                None,
                None,
                None,
                false,
                "wasm",
                false,
                PackageProviderCarriage::Full,
                PackageHirLayout::Pretty,
                Some(preflight),
            )
            .unwrap()
        });
        assert_eq!(
            report.preflight.analyses, 1,
            "mismatch `{label}` must record preflight analysis"
        );
        assert_eq!(
            report.prepare.analyses, 1,
            "mismatch `{label}` must fall back to prepare analysis"
        );
        assert_eq!(
            report.prepare.modules_analyzed, 4,
            "mismatch `{label}` must re-analyze all 4 modules in prepare"
        );
    }
}

#[test]
fn manifest_budget_change_between_preflight_and_prepare_falls_back() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = dir.path().join("pkg");
    write_diamond_package(&pkg, "[check]\ncomplexity-budget = 8\n");
    let abs_pkg = faber_cli::package::absolutize_path(&pkg);

    let preflight_config = package_analysis_config(&abs_pkg, None);
    let preflight = run_preflight_analysis(
        &abs_pkg,
        &preflight_config,
        LocaleLoaderKind::EmbeddedProduct,
        false,
    );

    // Simulate a manifest budget edit between preflight and prepare.
    std::fs::write(
        pkg.join("faber.toml"),
        "[package]\nname = \"reuse\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[check]\ncomplexity-budget = 2\n",
    )
    .unwrap();

    let (_, report) = phase_counts::capture("emit", "wasm", || {
        prepare_with_options_and_preflight(
            abs_pkg.to_str().unwrap(),
            None,
            true,
            false,
            false,
            None,
            None,
            None,
            false,
            "wasm",
            false,
            PackageProviderCarriage::Full,
            PackageHirLayout::Pretty,
            Some(preflight),
        )
        .unwrap()
    });
    assert_eq!(report.prepare.analyses, 1);
    assert_eq!(report.prepare.modules_analyzed, 4);
}
