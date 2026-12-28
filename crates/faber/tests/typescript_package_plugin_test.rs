//! TypeScript package routing through an installed external emitter.
#![cfg(all(unix, feature = "hir-fhir"))]

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

fn command(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    command.env("FABER_BARE_PLUGIN_DIR", dir.join(".faber/emitters"));
    command.env("HOME", dir);
    command.env(
        "PATH",
        std::env::join_paths([dir, Path::new("/usr/bin"), Path::new("/bin")]).unwrap(),
    );
    command
}

fn schema_fixture(text: &str) -> String {
    text.replace(
        "HIR_SCHEMA_FIXTURE",
        &radix_hir_fhir::SCHEMA_VERSION.to_string(),
    )
}

#[test]
fn typescript_manifest_check_and_build_use_external_emitter() {
    let dir = tempfile::tempdir().unwrap();
    let package = dir.path().join("app");
    let emitters = dir.path().join(".faber/emitters");
    std::fs::create_dir_all(&package).unwrap();
    std::fs::create_dir_all(&emitters).unwrap();
    std::fs::write(
        package.join("faber.toml"),
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \".\"\nentry = \"main.fab\"\n\n[build]\ntarget = \"ts\"\nkind = \"bin\"\n\n[product]\nkind = \"browser-app\"\nemit = \"typescript\"\n",
    )
    .unwrap();
    std::fs::write(
        package.join("main.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain { let signed x ← 1 + 2 }\n",
    )
    .unwrap();
    let descriptor = schema_fixture(
        r#"{"protocol_version":1,"target":"ts","input_tiers":[{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}],"supports_package":true,"supports_build":true,"distinct_build_verb":true,"output_extension":"mjs"}"#,
    );
    let executable = emitters.join("faber-emit-ts");
    std::fs::write(
        &executable,
        format!(
            "#!/bin/sh\nif [ \"$1\" = capabilities ]; then printf '%s\\n' '{descriptor}'; else test \"$1\" = build || exit 1; test -f \"$2/package.json\" || exit 1; printf invoked > \"$MARKER\"; printf artifact; fi\n"
        ),
    )
    .unwrap();
    std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o755)).unwrap();
    let marker = dir.path().join("invoked");
    let checked = command(dir.path())
        .arg("check")
        .arg(&package)
        .output()
        .unwrap();
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stderr)
    );
    assert!(!marker.exists(), "check must not invoke the emitter");
    let built = command(dir.path())
        .env("MARKER", &marker)
        .args(["build", "--out-dir"])
        .arg(dir.path())
        .arg(&package)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "{}",
        String::from_utf8_lossy(&built.stderr)
    );
    assert_eq!(std::fs::read(&marker).unwrap(), b"invoked");
    assert_eq!(
        std::fs::read(dir.path().join("app.mjs")).unwrap(),
        b"artifact"
    );

    std::fs::remove_file(&executable).unwrap();
    let checked_without_plugin = command(dir.path())
        .arg("check")
        .arg(&package)
        .output()
        .unwrap();
    assert!(
        checked_without_plugin.status.success(),
        "{}",
        String::from_utf8_lossy(&checked_without_plugin.stderr)
    );
    let missing_plugin = command(dir.path())
        .args(["build", "--out-dir"])
        .arg(dir.path())
        .arg(&package)
        .output()
        .unwrap();
    assert!(!missing_plugin.status.success());
    assert!(
        String::from_utf8_lossy(&missing_plugin.stderr).contains("faber-emit-ts"),
        "{}",
        String::from_utf8_lossy(&missing_plugin.stderr)
    );

    std::fs::write(package.join("main.fab"), "not valid Faber").unwrap();
    let invalid = command(dir.path())
        .arg("check")
        .arg(&package)
        .output()
        .unwrap();
    assert!(
        !invalid.status.success(),
        "invalid source must fail analysis"
    );
}
