use super::*;

#[cfg(feature = "mir-clif")]
#[test]
fn run_installs_embedded_norma_for_single_file_console() {
    const CHILD: &str = "FABER_RUN_EMBEDDED_NORMA_CHILD";
    if let Some(root) = std::env::var_os(CHILD) {
        let root = PathBuf::from(root);
        faber_cli::package::register_clif_runtime();
        // Simulate a stale fallback without console. It precedes the checkout fallback,
        // so the run must install the embedded provider before single-file analysis.
        radix::program::set_configured_library_home(None);
        radix::program::set_norma_fallback_library_home(Some(root.join("stale")));
        let mut args = run_args(root.join("main.fab"), Some(DeviceChoice::Cpu));
        args.target = Some(crate::cli::RunTarget::ClifJit);
        cmd_run(&args, None);
        return;
    }
    let dir = temp_dir("embedded-norma-run");
    std::fs::create_dir_all(dir.join("stale/norma/src")).unwrap();
    std::fs::write(dir.join("main.fab"), "main { print 42 }\n").unwrap();
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "commands::run::tests::embedded_library_test::run_installs_embedded_norma_for_single_file_console", "--nocapture"])
        .env(CHILD, &*dir)
        .env("HOME", &*dir)
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("42\n"));
}

#[cfg(all(feature = "mir-clif", unix))]
#[test]
fn run_uses_in_tree_norma_with_readonly_home_and_writable_cache_override() {
    use std::os::unix::fs::PermissionsExt;

    const CHILD: &str = "FABER_RUN_READONLY_CACHE_CHILD";
    if let Some(root) = std::env::var_os(CHILD) {
        let root = PathBuf::from(root);
        faber_cli::package::register_clif_runtime();
        radix::program::set_configured_library_home(None);
        radix::program::set_norma_fallback_library_home(None);
        let mut args = run_args(root.join("hello.fab"), Some(DeviceChoice::Cpu));
        args.target = Some(crate::cli::RunTarget::ClifJit);
        cmd_run(&args, None);
        return;
    }

    struct RestorePermissions(PathBuf);
    impl Drop for RestorePermissions {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o755));
        }
    }

    let dir = temp_dir("readonly-home-cache");
    let ro_home = dir.join("ro-home");
    std::fs::create_dir_all(&ro_home).unwrap();
    std::fs::write(
        dir.join("hello.fab"),
        "+++ toml\nlocale = \"en\"\n\n+++ faber\nimport from \"norma:console\"\n\nmain {\n    console.out ⇇ \"Hello, world!\\n\"\n}\n",
    )
    .unwrap();
    std::fs::set_permissions(&ro_home, std::fs::Permissions::from_mode(0o555)).unwrap();
    let _restore = RestorePermissions(ro_home.clone());

    if std::fs::create_dir(ro_home.join(".probe")).is_ok() {
        let _ = std::fs::remove_dir(ro_home.join(".probe"));
        return;
    }

    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "commands::run::tests::embedded_library_test::run_uses_in_tree_norma_with_readonly_home_and_writable_cache_override",
            "--nocapture",
        ])
        .env(CHILD, &*dir)
        .env("HOME", &ro_home)
        .env_remove("XDG_CACHE_HOME")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "in-tree Norma must resolve despite an unwritable cache:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("Hello, world!\n"),
        "unexpected stdout:\n{}",
        String::from_utf8_lossy(&output.stdout)
    );

    // Pointing XDG_CACHE_HOME at a writable directory recovers the exact same run.
    let ok = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "commands::run::tests::embedded_library_test::run_uses_in_tree_norma_with_readonly_home_and_writable_cache_override",
            "--nocapture",
        ])
        .env(CHILD, &*dir)
        .env("HOME", &ro_home)
        .env("XDG_CACHE_HOME", dir.join("cache"))
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "writable XDG_CACHE_HOME must succeed:\n{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert!(
        dir.join("cache/faber").is_dir(),
        "writable override must materialize the embedded runtime"
    );
    assert!(
        String::from_utf8_lossy(&ok.stdout).contains("Hello, world!\n"),
        "unexpected stdout:\n{}",
        String::from_utf8_lossy(&ok.stdout)
    );
}
