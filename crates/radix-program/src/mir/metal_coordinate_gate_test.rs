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
                let errors = result.expect_err("authored range must be refused");
                assert!(
                    errors
                        .iter()
                        .any(|d| d.args.iter().any(|a| a.name == "issue"
                            && a.value == "ranged_policy_target_unsupported_not_yet")),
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
