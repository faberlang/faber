//! Per-module external package transport through the product CLI.

use super::*;

#[test]
fn external_per_module_packages_emit_and_build_real_ir() {
    let dir = tempfile::tempdir().unwrap();
    for (name, tiers, extra, package_name, hir, mir, kir) in [
        (
            "packagehir",
            &schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#),
            r#", "host_float_widen":true"#,
            "kernel-imported-generic",
            true,
            false,
            false,
        ),
        (
            "packagehybrid",
            &schema_fixture(
                r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#,
            ),
            r#", "host_float_widen":true, "kir_target":"metal""#,
            "kernel-imported-generic",
            true,
            false,
            true,
        ),
    ] {
        let descriptor = format!(
            r#"{{"protocol_version":1,"target":"{name}","input_tiers":[{tiers}],"supports_package":true,"supports_build":true,"output_extension":"out"{extra}}}"#
        );
        let script = format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then printf '%s\\n' '{descriptor}'; else cp -R \"$2\" \"$CAPTURE\"; printf artifact; fi\n"
        );
        let executable = dir.path().join(format!("faber-emit-{name}"));
        std::fs::write(&executable, script).unwrap();
        std::fs::set_permissions(executable, std::fs::Permissions::from_mode(0o755)).unwrap();
        let package = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/product")
            .join(package_name);
        let targets = command(dir.path()).arg("targets").output().unwrap();
        assert!(
            String::from_utf8_lossy(&targets.stdout)
                .lines()
                .any(|row| row.starts_with(&format!("{name} available=yes"))
                    && row.contains("build=yes run=no package=yes"))
        );
        for build in [false, true] {
            let capture = dir.path().join(format!("capture-{name}-{build}"));
            let mut cmd = command(dir.path());
            cmd.env("CAPTURE", &capture);
            if build {
                cmd.args(["build", "--target", name, "--out-dir"])
                    .arg(dir.path());
            } else {
                cmd.args(["emit", "--target", name, "--package"]);
            }
            let output = cmd.arg(&package).output().unwrap();
            assert!(
                output.status.success(),
                "{name}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            if build {
                assert_eq!(
                    std::fs::read(dir.path().join(format!("{package_name}.out"))).unwrap(),
                    b"artifact"
                );
            } else {
                assert_eq!(output.stdout, b"artifact");
            }
            let metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(capture.join("package.json")).unwrap())
                    .unwrap();
            assert_eq!(metadata["entry"], "main.fab");
            assert!(metadata["manifest"].as_str().unwrap().contains("[package]"));
            let modules = metadata["modules"].as_array().unwrap();
            assert_eq!(modules.len(), 2);
            let entry = modules
                .iter()
                .find(|module| module["source"] == "main.fab")
                .unwrap();
            assert!(!entry["imports"].as_array().unwrap().is_empty());
            for module in modules {
                let document =
                    std::fs::read_to_string(capture.join(module["document"].as_str().unwrap()))
                        .unwrap();
                let sections = radix::module::driver::split_frontmatter(&document).unwrap();
                assert_eq!(sections.hir_section().is_some(), hir);
                assert_eq!(sections.mir_section().is_some(), mir);
                assert!(sections.kir_section().is_none());
                if let Some(section) = sections.hir_section() {
                    radix_hir_fhir::decode_sexp(section.content).unwrap();
                }
                if let Some(section) = sections.mir_section() {
                    radix_mir::sexp::serde_codec::decode_document(section.content).unwrap();
                }
            }
            assert_eq!(metadata["device"].is_string(), kir);
            if kir {
                let document =
                    std::fs::read_to_string(capture.join(metadata["device"].as_str().unwrap()))
                        .unwrap();
                let sections = radix::module::driver::split_frontmatter(&document).unwrap();
                assert!(
                    !radix_kir::program_codec::decode_programs(
                        sections.kir_section().unwrap().content
                    )
                    .unwrap()
                    .is_empty()
                );
                assert!(sections.hir_section().is_none() && sections.mir_section().is_none());
            }
        }
    }
}
