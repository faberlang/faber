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
