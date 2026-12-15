#![cfg(feature = "private-tests")]
//! End-to-end CLIF JIT execution regression for statically proven `list.take(k)`,
//! `list.take_last(k)`, and `list.drop(k)` calls alongside unproven OOB `catch` handlers.

#![cfg(feature = "mir-clif")]

const CORPUS_CASE: &str =
    include_str!("../../../../corpus/behavior/lista/lista-count-methods-proven-discharge/main.fab");

fn corpus_body_and_stdout() -> (&'static str, &'static str) {
    let (_, after_faber) = CORPUS_CASE
        .split_once("+++ faber\n")
        .expect("corpus case declares a faber section");
    let (body, stdout) = after_faber
        .split_once("\n+++ text stdout\n")
        .expect("corpus case declares a stdout section");
    (body, stdout)
}

#[test]
fn proven_list_count_methods_and_oob_catch_execute_on_clif_jit() {
    const CHILD: &str = "RADIX_PROVEN_COUNT_METHODS_JIT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let dir = tempfile::tempdir().expect("temp dir");
        let entry = dir.path().join("main.fab");
        let (body, _) = corpus_body_and_stdout();
        std::fs::write(&entry, body).expect("write entry");
        let analysis =
            faber_cli::package::config_with_locale(crate::codegen::Target::HirTypeScript, &entry, Some("en"), None)
                .expect("locale config");
        faber_cli::package::cmd_run_clif_jit(
            &entry,
            Some("en"),
            None,
            Default::default(),
            Some(analysis),
            radix_program::mir::DeviceSelection::Cpu,
            Default::default(),
            false,
            Default::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("JIT command returned");
    }
    let child = std::process::Command::new(std::env::current_exe().expect("test exe"))
        .args([
            "--exact",
            "mir::count_methods_proven_jit_test::proven_list_count_methods_and_oob_catch_execute_on_clif_jit",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .expect("spawn child");
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "rc={:?}\n{stderr}", child.status.code());
    let stdout = String::from_utf8_lossy(&child.stdout);
    let actual = stdout
        .split_once("running 1 test\n")
        .expect("test banner")
        .1;
    let (_, expected) = corpus_body_and_stdout();
    assert_eq!(actual, expected, "CLIF JIT stdout mismatch");
}
