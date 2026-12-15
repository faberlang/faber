#![cfg(feature = "private-tests")]
//! `corpus/behavior/ad-activation/air-sigmoid` on the Cranelift JIT.
//!
//! The case checks the AIR-lane `sigmoid` forward values and the generated
//! reverse-AD companion. Running it here pins the printed values from source
//! through companion generation, MIR lowering and the JIT, so the case's
//! expected stdout is proven rather than typed from an analytic oracle: the
//! `0.5 * (1 + tanh(0.5 * x))` identity rounds `tanh` once and may sit one ulp
//! off the correctly rounded value.

#![cfg(all(feature = "device", feature = "mir-clif"))]

use crate::Target;

fn case_fixture() -> &'static str {
    include_str!("../../../../corpus/behavior/ad-activation/air-sigmoid/main.fab")
}

#[test]
fn air_sigmoid_corpus_case_runs_on_clif_jit() {
    const CHILD: &str = "FABER_AIR_SIGMOID_JIT_CHILD";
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
            "driver::air_sigmoid_corpus_jit_tests::air_sigmoid_corpus_case_runs_on_clif_jit",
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
        "air-sigmoid CLIF-JIT run failed (status {:?}): stdout={stdout:?} stderr={stderr:?}",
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

#[test]
fn cross_package_ad_product_runs_on_clif_jit() {
    const CHILD: &str = "FABER_CROSS_PACKAGE_AD_JIT_CHILD";
    let case = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus/product/cross-package-ad");
    let entry = case.join("src/main.fab");
    if std::env::var_os(CHILD).is_some() {
        faber_cli::package::register_clif_runtime();
        let (config, pack) = faber_cli::package::config_with_locale(Target::MirClif, &entry, None, None).unwrap();
        faber_cli::package::cmd_run_clif_jit(
            &entry,
            None,
            None,
            Default::default(),
            Some((config.with_library_home(case.join("libhome")), pack)),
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
            "driver::air_sigmoid_corpus_jit_tests::cross_package_ad_product_runs_on_clif_jit",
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
        "status {:?}: stdout={stdout:?} stderr={stderr:?}",
        output.status.code()
    );
    let fixture = std::fs::read_to_string(entry).unwrap();
    let expected = fixture.split_once("+++ text stdout\n").unwrap().1;
    let actual = stdout
        .split_once("running 1 test\n")
        .map_or(stdout.as_ref(), |(_, rest)| rest);
    assert_eq!(actual, expected, "stderr={stderr:?}");
}
