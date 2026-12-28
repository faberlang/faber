//! Disk emitters cannot silently change the bare CLI's first-party targets.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn bare_ignores_installed_rust_and_aliases_but_discovers_custom_plugins() -> std::io::Result<()> {
    let home = tempfile::tempdir()?;
    let dir = home.path().join(".faber/emitters");
    fs::create_dir_all(&dir)?;
    for name in ["rust", "wasm", "custom"] {
        let path = dir.join(format!("faber-emit-{name}"));
        fs::write(
            &path,
            format!("#!/bin/sh\n: > \"$HOME/{name}.called\"\nexit 69\n"),
        )?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o755))?;
    }
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_faber-bare"))
            .env("HOME", home.path())
            .env("PATH", &dir)
            .env("FABER_TOOLCHAIN_DIR", home.path())
            .env_remove("FABER_BARE_PLUGIN_DIR")
            .args(args)
            .output()
    };
    let listing = run(&["targets"])?;
    assert!(listing.status.success());
    let text = String::from_utf8_lossy(&listing.stdout);
    assert!(text.lines().any(|row| row.starts_with("custom ")), "{text}");
    assert!(home.path().join("custom.called").exists());
    let source = home.path().join("main.fab");
    fs::write(&source, "+++ toml\nlocale = \"en\"\n+++ faber\nmain {}\n")?;
    for name in ["rust", "wasm", "wat"] {
        assert!(
            !text.lines().any(|row| row.starts_with(&format!("{name} "))),
            "{text}"
        );
        let output = run(&["emit", "-t", name, source.to_str().unwrap()])?;
        assert_eq!(output.status.code(), Some(69), "{output:?}");
    }
    assert!(!home.path().join("rust.called").exists());
    assert!(!home.path().join("wasm.called").exists());
    Ok(())
}
