use super::*;

#[test]
fn clif_jit_analysis_admits_committed_byte_slice_views() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/byte-slice-view");
    for case in [
        "byte-slice-view-valid-offset",
        "byte-slice-view-fails-alternate-exit",
    ] {
        let path = root.join(case).join("main.fab");
        let source = std::fs::read_to_string(&path).expect("read corpus case");
        let source = source
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split("\n+++ ")
            .next()
            .unwrap();
        for no_package in [false, true] {
            let (config, _) = clif_jit_analysis_config(
                &path,
                None,
                None,
                radix::module::driver::DeviceMode::Explicit,
                no_package,
            )
            .expect("clif configuration");
            assert_eq!(config.target, radix::module::Target::MirClif);
            let result = radix::services::check_diagnostics_for_source_with_config(
                &path.display().to_string(),
                source,
                false,
                None,
                None,
                &config,
            );
            assert!(
                result.success,
                "{case} no_package={no_package}: {:?}",
                result.diagnostics
            );
        }
    }
}

#[test]
fn analysis_config_preserves_other_target_refusals() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/behavior/byte-slice-view/byte-slice-view-valid-offset/main.fab");
    let source = std::fs::read_to_string(&path).expect("read corpus case");
    let source = source
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    for target in [
        radix::module::Target::MirWasm,
        radix::module::Target::MirStepper,
    ] {
        let (config, _) = analysis_config(
            target,
            &path,
            None,
            None,
            radix::module::driver::DeviceMode::Explicit,
            true,
        )
        .expect("configuration");
        let result = radix::services::check_diagnostics_for_source_with_config(
            &path.display().to_string(),
            source,
            false,
            None,
            None,
            &config,
        );
        assert!(
            result.diagnostics.iter().any(|d| d.diagnostic_id
                == Some(radix::module::diagnostics::DiagnosticId::SliceViewTargetUnsupported)),
            "{target:?}: {:?}",
            result.diagnostics
        );
    }
}
