#![cfg(feature = "private-tests")]

#[test]
fn post_eval_policy_float_clif_jit() {
    use std::io::Write;
    const CASE: &str = include_str!("../../../../corpus/behavior/policy-float/post-eval-valid.fab");
    const HELPER: &str = include_str!("../../../../corpus/behavior/policy-float/post-eval-values.fab");
    const CHILD: &str = "RADIX_POST_EVAL_POLICY_FLOAT_CHILD";
    const MARKER: &str = "-- program stdout --\n";
    let (_, sections) = CASE.split_once("+++ faber\n").unwrap();
    let (body, expected) = sections.split_once("\n+++ text stdout\n").unwrap();
    if let Some(path) = std::env::var_os(CHILD) {
        let entry = std::path::PathBuf::from(path);
        faber_cli::package::register_clif_runtime();
        let config = faber_cli::package::config_with_locale(crate::Target::MirClif, &entry, Some("en"), None).unwrap();
        print!("{MARKER}");
        std::io::stdout().flush().unwrap();
        faber_cli::package::cmd_run_clif_jit(
            &entry,
            Some("en"),
            None,
            Default::default(),
            Some(config),
            radix_program::mir::DeviceSelection::Cpu,
            Default::default(),
            false,
            Default::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("JIT compilation or execution returned");
    }
    let dir = tempfile::tempdir().unwrap();
    let entry = dir.path().join("post-eval-valid.fab");
    std::fs::write(&entry, body).unwrap();
    std::fs::write(dir.path().join("post-eval-values.fab"), HELPER).unwrap();
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::post_eval_policy_float_test::post_eval_policy_float_clif_jit",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, &entry)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "compile/JIT failed: {:?}\nstdout: {stdout}\nstderr: {stderr}",
        output.status
    );
    assert_eq!(
        stdout.split_once(MARKER).expect("JIT output marker").1,
        expected,
        "stderr: {stderr}"
    );
    assert_eq!(expected.lines().count(), 15);
}
