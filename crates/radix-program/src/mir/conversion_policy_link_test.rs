//! Package-level conversion `via` policy validation for AIR and localized numeric-host instances.

use super::*;

fn write_package(
    dir: &std::path::Path,
    util_source: &str,
    main_source: &str,
    locale: Option<&str>,
) -> std::path::PathBuf {
    let src = dir.join("src");
    fs::create_dir_all(&src).expect("create package src");
    let locale_section =
        locale.map_or_else(String::new, |id| format!("\n[locale]\nlocale = \"{id}\"\n"));
    fs::write(
        dir.join("faber.toml"),
        format!(
            r#"[package]
name = "conversion-policy-link"
version = "1.0.0"
edition = "balbus"

[paths]
source = "src"
entry = "main.fab"

[build]
kind = "bin"
{locale_section}"#
        ),
    )
    .expect("write faber.toml");
    fs::write(src.join("util.fab"), util_source).expect("write util.fab");
    fs::write(src.join("main.fab"), main_source).expect("write main.fab");
    src.join("main.fab")
}

#[test]
fn package_air_conversion_policy_mismatch_is_rejected_and_valid_binding_passes() {
    let util = r#"@ radix lane "air"
@ public
fn quantize<via Round>(f32 x) → i32 {
    return x ↦ i32 via Round ⊥ 0
}
"#;
    let main_mismatch = r#"import from "./util" * as utilModule

main {
    let f32 x ← 1.5
    print utilModule.quantize<via hex>(x)
}
"#;
    let mismatch_dir = crate::test_support::test_temp_dir("air-conv-policy-mismatch");
    let mismatch_entry = write_package(mismatch_dir.as_ref(), util, main_mismatch, None);
    let errors = with_interpreted_lowered_package_mir(
        &Config::default(),
        &mismatch_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect_err("package AIR specialization must reject incompatible conversion policy binding");
    assert!(
        errors.iter().any(|diag| {
            diag.code.as_deref() == Some("SEM016")
                && diag.issue() == Some("conversio_via_policy_param_mismatch")
                && radix_module::diagnostics::arg_value(&diag.args, "hint") == Some("hex")
        }),
        "expected SEM016 conversio_via_policy_param_mismatch(hint=hex), got {errors:?}"
    );

    let main_valid = r#"import from "./util" * as utilModule

main {
    let f32 x ← 1.5
    print utilModule.quantize<via floor>(x)
}
"#;
    let valid_dir = crate::test_support::test_temp_dir("air-conv-policy-valid");
    let valid_entry = write_package(valid_dir.as_ref(), util, main_valid, None);
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &valid_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .unwrap_or_else(|errors| {
        panic!(
            "package AIR specialization must accept valid conversion policy binding, got {errors:?}"
        )
    });
}

#[test]
fn package_numeric_host_localized_conversion_policy_binding_is_accepted_and_mismatch_rejected() {
    let util = r#"@ öffentlich
funktion quantize<über Round>(f32 x) → i32 {
    rückgabe x ↦ i32 über Round ⊥ 0
}
"#;
    let main_valid = r#"importiere aus "./util" * als utilModule

start {
    sei f32 x ← 1.5
    drucke utilModule.quantize<über abrunden>(x)
}
"#;
    let valid_dir = crate::test_support::test_temp_dir("de-conv-policy-valid");
    let valid_entry = write_package(valid_dir.as_ref(), util, main_valid, Some("de"));
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &valid_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .unwrap_or_else(|errors| {
        panic!("localized package conversion policy binding `abrunden` must pass, got {errors:?}")
    });

    let main_mismatch = r#"importiere aus "./util" * als utilModule

start {
    sei f32 x ← 1.5
    drucke utilModule.quantize<über hex>(x)
}
"#;
    let mismatch_dir = crate::test_support::test_temp_dir("de-conv-policy-mismatch");
    let mismatch_entry = write_package(mismatch_dir.as_ref(), util, main_mismatch, Some("de"));
    let errors = with_interpreted_lowered_package_mir(
        &Config::default(),
        &mismatch_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect_err("localized package conversion policy mismatch must be rejected");
    assert!(
        errors.iter().any(|diag| {
            diag.code.as_deref() == Some("SEM016")
                && diag.issue() == Some("conversio_via_policy_param_mismatch")
                && radix_module::diagnostics::arg_value(&diag.args, "hint") == Some("hex")
        }),
        "expected SEM016 conversio_via_policy_param_mismatch(hint=hex), got {errors:?}"
    );
}

#[test]
fn package_operator_policy_valid_and_mismatch_across_air_and_localized_host() {
    let air_util = r#"@ radix lane "air"
@ public
fn find_gt2<via Op>(tensor<f32, [4]> xs) → f32 ∪ none {
    return reduce via Op from xs let v { return v ≻ 2.0 }
}
"#;
    let air_main_valid = r#"import from "./util" * as utilModule

main {
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    print utilModule.find_gt2<via first>(xs) coalesce 0.0
}
"#;
    let air_valid_dir = crate::test_support::test_temp_dir("air-op-policy-valid");
    let air_valid_entry = write_package(air_valid_dir.as_ref(), air_util, air_main_valid, None);
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &air_valid_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .unwrap_or_else(|errors| {
        panic!("package AIR reduction policy `first` must pass, got {errors:?}")
    });

    let air_main_mismatch = r#"import from "./util" * as utilModule

main {
    let tensor<f32, [4]> xs ↤ [1.0, 2.0, 3.0, 4.0]
    print utilModule.find_gt2<via asc>(xs) coalesce 0.0
}
"#;
    let air_mismatch_dir = crate::test_support::test_temp_dir("air-op-policy-mismatch");
    let air_mismatch_entry =
        write_package(air_mismatch_dir.as_ref(), air_util, air_main_mismatch, None);
    let errors = with_interpreted_lowered_package_mir(
        &Config::default(),
        &air_mismatch_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect_err("package AIR reduction policy mismatch must be rejected");
    assert!(
        errors
            .iter()
            .any(|diag| diag.issue() == Some("reducta_unknown_operator")),
        "expected reducta_unknown_operator, got {errors:?}"
    );

    let de_util = r#"@ öffentlich
funktion sort_nums<über Dir>(liste<ganzzahl> xs) → liste<ganzzahl> {
    rückgabe sortiere über Dir aus xs
}
"#;
    let de_main_valid = r#"importiere aus "./util" * als utilModule

start {
    sei liste<ganzzahl> xs ← [3, 1, 2]
    drucke utilModule.sort_nums<über absteigend>(xs)
}
"#;
    let de_valid_dir = crate::test_support::test_temp_dir("de-sort-policy-valid");
    let de_valid_entry = write_package(de_valid_dir.as_ref(), de_util, de_main_valid, Some("de"));
    with_interpreted_lowered_package_mir(
        &Config::default(),
        &de_valid_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .unwrap_or_else(|errors| {
        panic!("localized package sort direction `absteigend` must pass, got {errors:?}")
    });

    let de_main_mismatch = r#"importiere aus "./util" * als utilModule

start {
    sei liste<ganzzahl> xs ← [3, 1, 2]
    drucke utilModule.sort_nums<über summe>(xs)
}
"#;
    let de_mismatch_dir = crate::test_support::test_temp_dir("de-sort-policy-mismatch");
    let de_mismatch_entry = write_package(
        de_mismatch_dir.as_ref(),
        de_util,
        de_main_mismatch,
        Some("de"),
    );
    let errors = with_interpreted_lowered_package_mir(
        &Config::default(),
        &de_mismatch_entry,
        &crate::test_support::test_mir_seams(),
        |_| {},
    )
    .expect_err("localized package sort policy mismatch must be rejected");
    assert!(
        errors
            .iter()
            .any(|diag| diag.issue() == Some("sort_unknown_direction")),
        "expected sort_unknown_direction, got {errors:?}"
    );
}
