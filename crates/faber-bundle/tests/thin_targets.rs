#![cfg(all(feature = "emit-rust", unix))]

use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn thin_keeps_rust_and_clif_but_rejects_an_installed_isa_plugin() {
    let temp = tempfile::tempdir().unwrap();
    let plugin = temp.path().join("faber-emit-isa");
    let marker = temp.path().join("invoked");
    std::fs::write(
        &plugin,
        format!(
            "#!/bin/sh\nprintf invoked > '{}'\nexit 0\n",
            marker.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&plugin, std::fs::Permissions::from_mode(0o755)).unwrap();
    let source = temp.path().join("main.fab");
    std::fs::write(&source, "+++ toml\nlocale = \"en\"\n\n+++ faber\nmain {}\n").unwrap();

    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_faber-thin"))
            .args(args)
            .env("HOME", temp.path())
            .env("PATH", temp.path())
            .env("FABER_TOOLCHAIN_DIR", temp.path())
            .output()
            .unwrap()
    };
    let json = run(&["targets", "--json"]);
    assert!(
        json.status.success(),
        "{}",
        String::from_utf8_lossy(&json.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert!(
        report["in_process_emitters"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "rust")
    );
    assert!(
        report["targets"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v["name"] == "clif" && v["available"] == true)
    );

    let listing = run(&["targets"]);
    assert!(listing.status.success());
    assert!(
        !String::from_utf8_lossy(&listing.stdout)
            .lines()
            .any(|line| line.starts_with("isa "))
    );
    let dispatch = run(&["emit", "-t", "isa", source.to_str().unwrap()]);
    assert_eq!(
        dispatch.status.code(),
        Some(69),
        "{}",
        String::from_utf8_lossy(&dispatch.stderr)
    );
    assert!(!marker.exists(), "thin invoked the installed ISA plugin");
}
