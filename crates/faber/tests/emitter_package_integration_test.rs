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
        (
            "packagemir",
            &schema_fixture(r#"{"tier":"mir","schema_version":PACKAGE_MIR_SCHEMA_FIXTURE}"#),
            "",
            "module-literal-text",
            false,
            true,
            false,
        ),
        (
            "packagethree",
            &schema_fixture(
                r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE},{"tier":"mir","schema_version":PACKAGE_MIR_SCHEMA_FIXTURE},{"tier":"kir","schema_version":KIR_SCHEMA_FIXTURE}"#,
            ),
            r#", "host_float_widen":true, "kir_target":"metal", "mir_options":{"range_guard_i64_edges":false}"#,
            "kernel-imported-generic",
            true,
            true,
            true,
        ),
    ] {
        let descriptor = format!(
            r#"{{"protocol_version":1,"target":"{name}","input_tiers":[{tiers}],"supports_package":true,"supports_build":true,"output_extension":"out"{extra}}}"#
        );
        let script = format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then printf '%s\\n' '{descriptor}'; else test -z \"$(cat)\" && cp -R \"$2\" \"$CAPTURE\" && printf artifact; echo package-plugin-note >&2; fi\n"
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
            assert!(String::from_utf8_lossy(&output.stderr).contains("package-plugin-note"));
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
                    radix_mir::sexp::serde_codec::decode_self_contained(section.content).unwrap();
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

#[test]
fn package_and_single_mir_schemas_are_admitted_separately() {
    let dir = tempfile::tempdir().unwrap();
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/module-literal-text");
    let source = dir.path().join("single.fab");
    std::fs::write(&source, "main { print 1 }\n").unwrap();
    let stdin_mir = schema_fixture(r#"{"tier":"mir","schema_version":MIR_SCHEMA_FIXTURE}"#);
    let arena_mir = schema_fixture(r#"{"tier":"mir","schema_version":PACKAGE_MIR_SCHEMA_FIXTURE}"#);
    let flags = r#", "supports_package":true, "supports_build":true, "output_extension":"out", "supports_run":true"#;
    plugin(dir.path(), "stdinmir", &stdin_mir, flags);
    plugin(dir.path(), "arenamir", &arena_mir, flags);
    plugin(
        dir.path(),
        "nopackage",
        &arena_mir,
        r#", "supports_build":true, "output_extension":"out""#,
    );
    plugin(
        dir.path(),
        "nobuild",
        &arena_mir,
        r#", "supports_package":true, "output_extension":"out""#,
    );
    plugin(
        dir.path(),
        "unsafeextension",
        &arena_mir,
        r#", "supports_package":true, "supports_build":true, "output_extension":"../out""#,
    );

    let targets = command(dir.path()).arg("targets").output().unwrap();
    assert_eq!(targets.status.code(), Some(0));
    let table = String::from_utf8(targets.stdout).unwrap();
    for (name, available, build, package) in [
        ("stdinmir", "yes", "yes", "no"),
        ("arenamir", "yes", "yes", "yes"),
        ("nopackage", "no", "no", "no"),
        ("nobuild", "yes", "no", "yes"),
        ("unsafeextension", "yes", "no", "yes"),
    ] {
        let prefix = format!(
            "{name} available={available} check=no build={build} run=no package={package} "
        );
        assert!(
            table.lines().any(|row| row.starts_with(&prefix)),
            "{prefix}: {table}"
        );
    }
    let stdin_row = table
        .lines()
        .find(|row| row.starts_with("stdinmir "))
        .unwrap();
    assert!(stdin_row.contains("declares_build=yes declares_run=yes declares_package=yes"));

    let artifact = dir.path().join("module-literal-text.out");
    std::fs::write(&artifact, "previous artifact").unwrap();
    for (name, action, input, status, diagnostic) in [
        (
            "stdinmir",
            "build",
            package.as_path(),
            70,
            "on the package route",
        ),
        (
            "arenamir",
            "emit",
            source.as_path(),
            70,
            "on the single-input route",
        ),
        (
            "nopackage",
            "build",
            package.as_path(),
            69,
            "does not support packages",
        ),
        (
            "nobuild",
            "build",
            package.as_path(),
            69,
            "does not support build",
        ),
        (
            "unsafeextension",
            "build",
            package.as_path(),
            78,
            "safe output_extension",
        ),
    ] {
        let mut cmd = command(dir.path());
        cmd.args([action, "--target", name]);
        if action == "build" {
            cmd.arg("--out-dir").arg(dir.path());
        } else {
            cmd.arg("-o").arg(&artifact);
        }
        let output = cmd.arg(input).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(status), "{name}: {stderr}");
        assert!(stderr.contains(diagnostic), "{name}: {stderr}");
        assert!(output.stdout.is_empty());
        assert_eq!(std::fs::read(&artifact).unwrap(), b"previous artifact");
    }
}

#[test]
fn mir_package_preserves_diagnostics_and_links_provider_documents() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("consumer");
    let home = dir.path().join("vendor");
    let provider = home.join("miremitterfixture");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(provider.join("src")).unwrap();
    std::fs::write(root.join("faber.toml"), "[package]\nname = \"consumer\"\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n[locale]\nlocale = \"en\"\n").unwrap();
    std::fs::write(root.join("main.fab"), "import from \"./local\" local\nimport from \"miremitterfixture:tools\" tools\nmain {\n    let int unused ← 1\n    print tools.plus_one(local.count())\n}\n").unwrap();
    std::fs::write(
        root.join("local.fab"),
        "@ public\nfn count() → int { return 42 }\n",
    )
    .unwrap();
    std::fs::write(provider.join("faber.toml"), "[package]\nname = \"miremitterfixture\"\nversion = \"0.1.0\"\n[library]\nprovider = \"miremitterfixture\"\n[paths]\nsource = \"src\"\n[build]\nkind = \"lib\"\ntargets = [\"rust\"]\n").unwrap();
    std::fs::write(provider.join("src/tools.fab"), "+++ toml\nlocale = \"en\"\n\n+++ faber\n@ public\nfn plus_one(int x) → int { return x + 1 }\n").unwrap();
    let caps = schema_fixture(
        r#"{"protocol_version":1,"target":"providerpkg","input_tiers":[{"tier":"mir","schema_version":PACKAGE_MIR_SCHEMA_FIXTURE}],"supports_package":true,"supports_build":true,"output_extension":"out"}"#,
    );
    let executable = dir.path().join("faber-emit-providerpkg");
    let artifact = dir.path().join("consumer.out");
    let capture = dir.path().join("wire");
    for refused in [false, true] {
        let refusal = if refused {
            r#"echo '{"kind":"refusal","category":"E_PLUGIN","shape":"provider-call","message":"package refused","file":"main.fab","span":{"start":1,"end":2}}' >&2"#
        } else {
            ":"
        };
        let script = format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then printf '%s\\n' '{caps}'; else test -z \"$(cat)\" || exit 64; cp -R \"$2\" \"$CAPTURE\" || exit 66; {refusal}; echo ordinary-plugin-note >&2; printf artifact; fi\n"
        );
        std::fs::write(&executable, script).unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o755)).unwrap();
        let output = command(dir.path())
            .env("CAPTURE", &capture)
            .args(["build", "--target", "providerpkg", "--library-home"])
            .arg(&home)
            .arg("--out-dir")
            .arg(dir.path())
            .arg(&root)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            if refused { Some(70) } else { Some(0) },
            "{stderr}"
        );
        // ALLOW_DIAGNOSTIC_RENDER_TEXT: verify both compiler and child diagnostics reach stderr.
        assert!(
            stderr.contains("W0014") && stderr.contains("ordinary-plugin-note"),
            "{stderr}"
        );
        if refused {
            assert!(
                stderr.contains("E_PLUGIN")
                    && stderr.contains("package refused")
                    && stderr.contains("main.fab"),
                "{stderr}"
            );
            assert!(output.stdout.is_empty());
            assert_eq!(std::fs::read(&artifact).unwrap(), b"previous artifact");
            continue;
        }
        assert_eq!(std::fs::read(&artifact).unwrap(), b"artifact");
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(capture.join("package.json")).unwrap()).unwrap();
        let main = metadata["modules"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["source"] == "main.fab")
            .unwrap();
        let binding = main["providers"]
            .as_array()
            .unwrap()
            .iter()
            .find(|p| p["binding"] == "tools")
            .unwrap();
        assert_eq!(binding["selective"], false);
        assert_eq!(binding["visibility"], "private");
        let unit = &metadata["mir_providers"][0];
        assert_eq!(unit["provider"], binding["provider"]);
        assert_eq!(unit["module"], binding["module"]);
        let link = main["mir_links"]
            .as_object()
            .unwrap()
            .values()
            .find(|link| link["document"] == unit["document"])
            .unwrap();
        let document =
            std::fs::read_to_string(capture.join(unit["document"].as_str().unwrap())).unwrap();
        let sections = radix::module::driver::split_frontmatter(&document).unwrap();
        assert!(sections.hir_section().is_none() && sections.kir_section().is_none());
        let mir = radix_mir::sexp::serde_codec::decode_self_contained(
            sections.mir_section().unwrap().content,
        )
        .unwrap();
        let body = mir
            .function_by_id(radix_mir::MirFunctionId(
                link["function"].as_u64().unwrap().try_into().unwrap(),
            ))
            .unwrap();
        assert_eq!(
            u64::from(body.source.unwrap().0),
            link["definition"].as_u64().unwrap()
        );
        assert_eq!(
            mir.validation()
                .interner
                .as_interner()
                .unwrap()
                .resolve(body.name.unwrap()),
            "plus_one"
        );
        std::fs::remove_dir_all(&capture).unwrap();
        std::fs::write(&artifact, "previous artifact").unwrap();
    }
}
