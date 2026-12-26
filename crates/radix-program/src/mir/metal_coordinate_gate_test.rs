#![cfg(feature = "private-tests")]
use super::with_check_lowered_package_mir;
use radix_module::{Config, Target};

#[test]
fn metal_coordinate_gate_survives_package_lowering() {
    let dir = crate::test_support::test_temp_dir("metal-coordinate-gate");
    let path = dir.path().join("main.fab");
    let source =
        include_str!("../../../../corpus/behavior/kernel-raw-bits/b32-right-shift-to-u32/main.fab");
    let config = Config::default()
        .with_target(Target::MirMetal)
        .with_dev_locale_root();
    for (source, reject) in [
        (source.to_owned(), false),
        (
            source.replace(
                "main {",
                "main {\n    let trapping<i32, 0 ‥ 10> checked ← 3\n    print checked",
            ),
            false,
        ),
        (
            source.replace(
                "main {",
                "fn witness_bound<size N>(trapping<i32, 0 ‥ N> x) → i32 { return x }\nmain {",
            ),
            true,
        ),
    ] {
        std::fs::write(&path, source).unwrap();
        with_check_lowered_package_mir(
            &config,
            &path,
            &crate::test_support::test_mir_seams(),
            |lowered| {
                let result = radix_codegen_shared::reject_ranged_int_type(
                    &lowered.validated.validation().types,
                    Target::MirMetal,
                );
                assert_eq!(result.is_err(), reject, "{result:?}");
            },
        )
        .unwrap_or_else(|errors| panic!("package: {errors:?}"));
    }
}

#[test]
fn metal_coordinate_gate_product_emit_package_and_isolated_file() {
    let dir = crate::test_support::test_temp_dir("metal-b32-product");
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    let path = dir.path().join("src/main.fab");
    std::fs::write(dir.path().join("faber.toml"), "[package]\nname = \"metal-b32-test\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n").unwrap();
    let source =
        include_str!("../../../../corpus/behavior/kernel-raw-bits/b32-right-shift-to-u32/main.fab");
    for (source, reject) in [
        (source.to_owned(), false),
        (
            source.replace(
                "main {",
                "main {\n    let trapping<i32, 0 ‥ 10> checked ← 3\n    print checked",
            ),
            false,
        ),
        (
            source.replace(
                "main {",
                "fn witness_bound<size N>(trapping<i32, 0 ‥ N> x) → i32 { return x }\nmain {",
            ),
            true,
        ),
    ] {
        std::fs::write(&path, source).unwrap();
        let scratch = crate::test_support::test_temp_dir("metal-b32-isolated");
        let staged = faber_cli::package::stage_no_package_source(&path, scratch.path()).unwrap();
        let (package_config, _) =
            faber_cli::package::config_with_locale(Target::MirMetal, &path, None, None).unwrap();
        let (isolated_config, _) =
            faber_cli::package::no_package_config_with_locale(Target::MirMetal, None, None)
                .unwrap();
        for (config, input) in [(&package_config, &path), (&isolated_config, &staged)] {
            let result = faber_cli::package::compile_package_metal_text(config, input);
            if reject {
                let errors = result.expect_err("authored witness range must be refused");
                assert!(
                    errors
                        .iter()
                        .any(|d| d.args.iter().any(|a| a.name == "issue"
                            && a.value == "ranged_witness_store_not_built_not_yet")),
                    "{errors:?}"
                );
            } else {
                let text = result.unwrap_or_else(|errors| panic!("emit: {errors:?}"));
                assert!(
                    text.contains("kernel void")
                        && text.contains("uint")
                        && text.contains(">>")
                        && text.contains("16"),
                    "{text}"
                );
            }
        }
    }
}

#[test]
fn metal_emit_accepts_ranged_u8_kernels_across_policies() {
    let dir = crate::test_support::test_temp_dir("metal-ranged-u8");
    std::fs::create_dir_all(dir.path().join("src")).unwrap();
    let path = dir.path().join("src/main.fab");
    std::fs::write(
        dir.path().join("faber.toml"),
        "[package]\nname = \"metal-ranged-u8\"\nversion = \"1.0.0\"\nedition = \"balbus\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n[build]\nkind = \"bin\"\n",
    )
    .unwrap();
    for (policy, needle) in [
        ("saturating<u8, 10 … 240>", "uchar"),
        ("wrapping<u8, 10 … 240>", "uchar"),
        ("trapping<u8, 10 … 240>", "kir_fault_write"),
    ] {
        let source = format!(
            r#"+++ toml
locale = "en"

+++ faber
@ public
kernel k<size N>(tensor<u32, [N]> a, mut tensor<u32, [N]> o) → void {{
    for from a at [i] thread lane let v {{
        let {policy} s ← (v ↦ i32 ⊥ 0) ↦ {policy}
        o[[i]] ← (s ↦ u8) ↦ u32
    }}
}}
main {{
    let tu32[4] a ← tu32[4] {{}}
    mut tu32[4] o ← tu32[4] {{}}
    do device {{ k<size 4>(a, mut o) }}
}}
"#
        );
        std::fs::write(&path, source).unwrap();
        let scratch = crate::test_support::test_temp_dir("metal-ranged-u8-isolated");
        let staged = faber_cli::package::stage_no_package_source(&path, scratch.path()).unwrap();
        let (package_config, _) =
            faber_cli::package::config_with_locale(Target::MirMetal, &path, None, None).unwrap();
        let (isolated_config, _) =
            faber_cli::package::no_package_config_with_locale(Target::MirMetal, None, None)
                .unwrap();
        for (config, input) in [(&package_config, &path), (&isolated_config, &staged)] {
            let text = faber_cli::package::compile_package_metal_text(config, input)
                .unwrap_or_else(|errors| panic!("{policy} failed to emit metal MSL: {errors:?}"));
            assert!(
                text.contains("kernel void") && text.contains(needle),
                "{policy} missing {needle}:\n{text}"
            );
        }
    }
}
