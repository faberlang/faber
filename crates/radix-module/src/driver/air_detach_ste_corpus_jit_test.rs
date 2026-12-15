#![cfg(feature = "private-tests")]
//! `corpus/behavior/ad-activation/air-detach-ste-gradients` on the Cranelift JIT.
//!
//! Pins the end-to-end AIR-lane `.detach()` straight-through estimator forward
//! values and generated reverse-AD companions through companion generation, MIR
//! lowering, and Cranelift JIT execution.

#![cfg(all(feature = "device", feature = "mir-clif"))]

use crate::Target;

fn case_fixture() -> &'static str {
    include_str!("../../../../corpus/behavior/ad-activation/air-detach-ste-gradients/main.fab")
}

#[test]
fn air_detach_ste_gradients_corpus_case_runs_on_clif_jit() {
    const CHILD: &str = "FABER_AIR_DETACH_STE_JIT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let dir = tempfile::tempdir().unwrap();
        let entry = dir.path().join("main.fab");
        let fixture = case_fixture();
        let body = fixture
            .split_once("+++ faber\n")
            .expect("corpus case declares a faber section")
            .1
            .split_once("\n+++ ")
            .expect("corpus case ends its faber section")
            .0;
        std::fs::write(&entry, body).unwrap();
        let analysis = faber_cli::package::config_with_locale(Target::HirTypeScript, &entry, Some("en"), None).unwrap();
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

    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "driver::air_detach_ste_corpus_jit_tests::air_detach_ste_gradients_corpus_case_runs_on_clif_jit",
            "--nocapture",
            "--quiet",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "air-detach-ste-gradients CLIF-JIT run failed (status {:?}): stdout={stdout:?} stderr={stderr:?}",
        output.status.code()
    );
    let expected = case_fixture()
        .split_once("+++ text stdout\n")
        .expect("corpus case declares a stdout section")
        .1;
    let actual = stdout
        .split_once("running 1 test\n")
        .map_or(stdout.as_ref(), |(_, rest)| rest);
    assert_eq!(actual, expected, "unexpected CLIF-JIT stdout; stderr={stderr:?}");
}
