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
        cmd_run(&args);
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
