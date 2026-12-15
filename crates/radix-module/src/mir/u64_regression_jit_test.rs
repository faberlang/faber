#![cfg(feature = "private-tests")]
#![cfg(feature = "mir-clif")]

use crate::driver::{Config, ModuleCompileRequest, Session, compile};
use crate::{ClifEngine, Output, Target};

#[test]
fn u64_text_index_reports_bounds_on_clif_jit() {
    const CHILD: &str = "RADIX_TEXT_U64_INDEX_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let source = include_str!("../../../../corpus/behavior/text-get/u64-index-at-i64-boundary-traps/main.fab");
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "index.fab", source, ModuleCompileRequest::default());
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("JIT compilation failed: {:?}", result.diagnostics);
        };
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::u64_regression_jit_test::u64_text_index_reports_bounds_on_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert_eq!(child.status.code(), Some(70), "{stderr}");
    assert!(stderr.contains("ERR021"), "{stderr}");
}

#[test]
fn u64_high_conversion_executes_on_clif_jit() {
    const CHILD: &str = "RADIX_HIGH_U64_CONVERSION_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let source = include_str!("../../../../corpus/behavior/exact-integer/u64-explicit-high-conversion/main.fab");
        faber_cli::package::register_clif_runtime();
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "conversion.fab", source, ModuleCompileRequest::default());
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("JIT compilation failed: {:?}", result.diagnostics);
        };
        match faber_cli::package::run_image_or_refuse(|| Ok(output.program)) {}
    }
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::u64_regression_jit_test::u64_high_conversion_executes_on_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "{stderr}");
    let stdout = String::from_utf8_lossy(&child.stdout);
    assert!(stdout.contains("true\ntrue\ntrue\ntrue\ntrue\n"), "{stdout}");
}

#[test]
fn inf_ranged_u64_corpus_executes_on_clif_jit() {
    const CHILD: &str = "RADIX_INF_RANGED_U64_CASE";
    const CASES: &[&str] = &[
        "endpoints",
        "small-below",
        "small-above",
        "small-negative",
        "full-negative",
        "high-below",
        "high-above",
        "high-narrow-above",
    ];
    if let Ok(case) = std::env::var(CHILD) {
        assert!(CASES.contains(&case.as_str()));
        let path = format!(
            "{}/../../corpus/behavior/store-policy/inf-ranged-u64-{case}/main.fab",
            env!("CARGO_MANIFEST_DIR")
        );
        use faber_cli::package::{self, DeviceChoice, HostRunRouting, KernelPolicy, mir::CpuDeviceShape};
        let input = std::path::Path::new(&path);
        package::register_clif_runtime();
        let kernel = KernelPolicy::default();
        let (config, pack) =
            package::config_with_locale(crate::Target::MirClif, input, None, None).expect("case configuration");
        package::cmd_run_clif_jit(
            input,
            None,
            None,
            kernel,
            Some((kernel.apply(config, Some(input)), pack)),
            DeviceChoice::Cpu.selection(),
            CpuDeviceShape::default(),
            false,
            HostRunRouting::default(),
            &[],
            None,
            Default::default(),
        );
        panic!("{case}: JIT returned without executing");
    }
    for case in CASES {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "mir::u64_regression_jit_test::inf_ranged_u64_corpus_executes_on_clif_jit",
                "--nocapture",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&child.stderr);
        if *case == "endpoints" {
            assert!(child.status.success(), "{case}: {stderr}");
            let stdout = String::from_utf8_lossy(&child.stdout);
            assert!(
                stdout.contains("1\n10\n11\n9223372036854775808\n18446744073709551615\n"),
                "{case}: {stdout}"
            );
        } else {
            assert_eq!(child.status.code(), Some(70), "{case}: {stderr}");
            assert!(stderr.contains("does not fit"), "{case}: {stderr}");
            assert!(stderr.contains("declaration of `value`"), "{case}: {stderr}");
        }
    }
}
