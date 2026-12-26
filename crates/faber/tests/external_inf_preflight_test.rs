//! External emitters must not run before unbounded integer admission.
#![cfg(unix)]

use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn external_inf_refuses_before_plugin_or_output() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("main.fab");
    std::fs::write(
        &source,
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio value(inf x) → inf { redde x }\n",
    )
    .unwrap();
    let emitters = dir.path().join(".faber/emitters");
    std::fs::create_dir_all(&emitters).unwrap();
    let artifact = dir.path().join("plugin-artifact");
    let output = dir.path().join("out");
    let mut routes: Vec<_> = radix_target::Target::ALL
        .iter()
        .filter_map(|target| {
            target
                .external_emitter_plugin()
                .map(|plugin| plugin.strip_prefix("faber-emit-").unwrap().to_owned())
        })
        .collect();
    routes.retain(|target| !matches!(target.as_str(), "rust" | "wasm" | "python"));
    routes.extend(["haskell".to_owned(), "future-plugin".to_owned()]);
    for target in routes {
        use clap::ValueEnum;
        assert!(
            faber_cli::target_catalog::FaberCliTarget::from_str(&target, true).is_err(),
            "registry plugin {target} bypasses external dispatch"
        );
        let plugin = emitters.join(format!("faber-emit-{target}"));
        std::fs::write(
            &plugin,
            "#!/bin/sh\necho invoked > plugin-artifact\nexit 1\n",
        )
        .unwrap();
        std::fs::set_permissions(&plugin, std::fs::Permissions::from_mode(0o755)).unwrap();
        for action in ["emit", "build", "cache"] {
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
            cmd.current_dir(dir.path())
                .env("FABER_BARE_PLUGIN_DIR", &emitters)
                .env("HOME", dir.path());
            cmd.args([
                if action == "cache" { "emit" } else { action },
                "--target",
                &target,
            ]);
            if action == "cache" {
                cmd.arg("--cache");
            }
            if action == "emit" {
                cmd.arg("-o").arg(&output);
            } else if action == "build" {
                cmd.arg("--out-dir").arg(dir.path());
            }
            let result = cmd.arg(&source).output().unwrap();
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(!result.status.success(), "{target} {action}");
            assert!(
                stderr.contains("inf_target_unsupported")
                    && stderr.contains(&target)
                    && stderr.contains(&format!("faber-emit-{target}")),
                "{target} {action}: {stderr}"
            );
            assert!(!artifact.exists(), "{target} {action} spawned the plugin");
            assert!(!output.exists());
            if action == "emit" {
                std::fs::write(&output, "existing").unwrap();
                let rerun = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
                    .current_dir(dir.path())
                    .env("FABER_BARE_PLUGIN_DIR", &emitters)
                    .env("HOME", dir.path())
                    .args(["emit", "--target", &target, "-o"])
                    .arg(&output)
                    .arg(&source)
                    .output()
                    .unwrap();
                assert!(!rerun.status.success());
                assert_eq!(std::fs::read(&output).unwrap(), b"existing");
                assert!(!artifact.exists());
                std::fs::remove_file(&output).unwrap();
            }
            assert!(
                std::fs::read_to_string(&source)
                    .unwrap()
                    .contains("functio value(inf x)")
            );
        }
    }
    let pkg = dir.path().join("package");
    std::fs::create_dir_all(pkg.join("src")).unwrap();
    std::fs::write(
        pkg.join("src/main.fab"),
        "+++ toml\nlocale = \"la\"\n\n+++ faber\nfunctio value(inf x) → inf { redde x }\n",
    )
    .unwrap();
    std::fs::write(pkg.join("faber.toml"), "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n[build]\ntarget = \"c\"\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n").unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(dir.path())
        .env("FABER_BARE_PLUGIN_DIR", &emitters)
        .env("HOME", dir.path())
        .arg("build")
        .arg(&pkg)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("inf_target_unsupported"));
    assert!(!artifact.exists());

    // The admitted wasm plugin bypasses the inf preflight refusal and is invoked.
    let wasm_artifact = dir.path().join("wasm-plugin-artifact");
    let wasm_plugin = emitters.join("faber-emit-wasm");
    std::fs::write(
        &wasm_plugin,
        "#!/bin/sh\necho invoked > wasm-plugin-artifact\nexit 1\n",
    )
    .unwrap();
    std::fs::set_permissions(&wasm_plugin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let wasm_result = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(dir.path())
        .env("FABER_BARE_PLUGIN_DIR", &emitters)
        .env("HOME", dir.path())
        .args(["emit", "--target", "wasm", "-o"])
        .arg(&output)
        .arg(&source)
        .output()
        .unwrap();
    let wasm_stderr = String::from_utf8_lossy(&wasm_result.stderr);
    assert!(
        !wasm_stderr.contains("inf_target_unsupported"),
        "wasm emit should not refuse inf in preflight: {wasm_stderr}"
    );
    assert!(
        wasm_artifact.exists(),
        "wasm emit should reach faber-emit-wasm plugin: {wasm_stderr}"
    );

    // The admitted python plugin bypasses the inf preflight refusal and is invoked.
    let python_artifact = dir.path().join("python-plugin-artifact");
    let python_plugin = emitters.join("faber-emit-python");
    std::fs::write(
        &python_plugin,
        "#!/bin/sh\necho invoked > python-plugin-artifact\nexit 1\n",
    )
    .unwrap();
    std::fs::set_permissions(&python_plugin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let python_result = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
        .current_dir(dir.path())
        .env("FABER_BARE_PLUGIN_DIR", &emitters)
        .env("HOME", dir.path())
        .args(["emit", "--target", "python", "-o"])
        .arg(&output)
        .arg(&source)
        .output()
        .unwrap();
    let python_stderr = String::from_utf8_lossy(&python_result.stderr);
    assert!(
        !python_stderr.contains("inf_target_unsupported"),
        "python emit should not refuse inf in preflight: {python_stderr}"
    );
    assert!(
        python_artifact.exists(),
        "python emit should reach faber-emit-python plugin: {python_stderr}"
    );
}
