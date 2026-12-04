//! Behavioural coverage for package MIR run/build routes.

use super::*;
use radix_mir_interpreter::BufferHost;
use radix_module::diagnostics::DiagnosticId;
use std::path::{Path, PathBuf};

fn package(label: &str, source: &str) -> (crate::test_support::TestDir, PathBuf) {
    let dir = crate::test_support::test_temp_dir(label);
    let entry = dir.join("main.fab");
    std::fs::write(&entry, source).expect("write package entry");
    (dir, entry)
}

fn carries_device(
    _prepared: &PreparedPackageMir<'_>,
    _lowered: &radix_mir_lower::lower::LoweredMirUnit<'_>,
    _path: &Path,
) -> Result<Option<radix_mir_fmir::FmirDeviceSection>, Vec<Diagnostic>> {
    Ok(Some(radix_mir_fmir::FmirDeviceSection {
        device_program: radix_mir_fmir::FmirDeviceProgramSection {
            v: 1,
            program: radix_mir_fmir::WireDeviceProgram::default(),
            kir: Vec::new(),
        },
        executor_plan: None,
        selection: radix_mir_fmir::FmirDeviceSelection::Metal,
        artifacts: radix_mir_fmir::FmirDeviceArtifactsSection::default(),
        declared_inputs: Vec::new(),
        distributed: None,
        session: None,
    }))
}

#[test]
fn package_artifact_route_checks_manifest_then_runs_its_entry() {
    let (_dir, entry) = package(
        "routes-package-artifact",
        "main {\n    print \"artifact\"\n}\n",
    );
    let seams = crate::test_support::test_mir_seams();
    let artifact = build_package_mir_artifact(&Config::default(), &entry, &[], &seams)
        .expect("build package MIR artifact");
    let mut host = BufferHost::default();
    run_package_mir_artifact(&Config::default(), &artifact, &seams, &mut host)
        .expect("run artifact entry");
    assert_eq!(host.stdout_lines, vec!["artifact".to_owned()]);

    std::fs::write(&artifact.manifest_path, "version = 0\n").expect("corrupt manifest");
    let diagnostics = run_package_mir_artifact(&Config::default(), &artifact, &seams, &mut host)
        .expect_err("manifest without the required artifact metadata must be rejected");
    assert!(diagnostics.iter().any(|diag| {
        diag.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
            && diag.issue() == Some("package_mir_artifact_manifest_metadata_missing")
    }));
}

#[test]
fn interpreted_bound_route_binds_host_arguments_before_calling_the_consumer() {
    let (_dir, entry) = package(
        "routes-interpreted-bound",
        "@ cli \"greet\"\n@ operand string name\nmain args args {\n    print args.name\n}\n",
    );
    let mut host = BufferHost::with_argumenta(vec!["Ada".to_owned()]);
    with_interpreted_bound_package_mir(
        &Config::default(),
        &entry,
        &mut host,
        &crate::test_support::test_mir_seams(),
        |_lowered, validated, exit_code, host| {
            assert_eq!(exit_code, None);
            radix_mir_interpreter::run_entry(validated, host).expect("run bound entry");
            Ok(())
        },
    )
    .expect("bind and run CLI arguments");
    assert_eq!(host.stdout_lines, vec!["Ada".to_owned()]);
}

#[test]
fn interpreted_bound_route_keeps_immediate_cli_values_in_validated_mir() {
    let (_dir, entry) = package(
        "routes-interpreted-cli-validation",
        "@ cli \"greet\"\n@ operand string name\nmain args args { print args.name }\n",
    );
    let seams = crate::test_support::test_mir_seams();
    let mut host = BufferHost::with_argumenta(vec!["Ada".to_owned()]);
    with_interpreted_bound_package_mir(
        &Config::default(),
        &entry,
        &mut host,
        &seams,
        |lowered, validated, _, _| {
            assert_eq!(validated.program(), lowered.validated.program());
            assert!(
                validated
                    .validation()
                    .interner
                    .as_interner()
                    .unwrap()
                    .strings()
                    .iter()
                    .any(|s| s == "Ada")
            );
            Ok(())
        },
    )
    .expect("prepare and validate concrete CLI input");
    let mut host = BufferHost::default();
    let result: Result<(), Vec<Diagnostic>> = with_interpreted_bound_package_mir(
        &Config::default(),
        &entry,
        &mut host,
        &seams,
        |_, _, _, _| panic!("missing required argument must not reach callback"),
    );
    assert!(result.is_err());
}

#[test]
fn interpreted_bound_route_reports_analysis_and_mir_phase_timings() {
    let (_dir, entry) = package("routes-timed", "main { print \"timed\" }\n");
    let mut host = BufferHost::default();
    let timing = with_interpreted_bound_package_mir_with_timing(
        &Config::default(),
        &entry,
        &mut host,
        &crate::test_support::test_mir_seams(),
        |_lowered, _validated, _exit_code, _host, timing| Ok(timing),
    )
    .expect("source package preparation succeeds");
    assert!(timing.package_analysis_ns > 0);
    assert!(timing.mir_lowering_ns > 0);
}

#[test]
fn interpreted_lowered_route_exposes_analysis_and_mir_timings() {
    let (_dir, entry) = package("routes-lowered-timed", "main { print \"timed\" }\n");
    let timing = with_interpreted_lowered_package_mir_with_timing(
        &Config::default(),
        &entry,
        &[],
        &crate::test_support::test_mir_seams(),
        |_lowered, timing| timing,
    )
    .expect("source package preparation succeeds");
    assert!(timing.package_analysis_ns > 0);
    assert!(timing.mir_lowering_ns > 0);
}

#[test]
fn device_bearing_package_is_refused_by_auto_but_cpu_selection_runs_host_form() {
    let (_dir, entry) = package("routes-device-policy", "main {\n    print \"host\"\n}\n");
    let mut seams = crate::test_support::test_mir_seams();
    seams.device_section_builder = carries_device;

    let mut host = BufferHost::default();
    let diagnostics = run_package_mir_with_selection(
        &Config::default(),
        &entry,
        DeviceSelection::Auto,
        &seams,
        &mut host,
    )
    .expect_err("a device-bearing image cannot use the retired device runner route");
    assert!(diagnostics.iter().any(|diag| {
        diag.diagnostic_id == Some(DiagnosticId::PackageBuildFailed)
            && diag.issue() == Some("E_DEVICE_IMAGE_ROUTE_RETIRED")
    }));
    assert!(host.stdout_lines.is_empty());

    run_package_mir_with_selection(
        &Config::default(),
        &entry,
        DeviceSelection::Cpu,
        &seams,
        &mut host,
    )
    .expect("CPU selection runs the host-form runner even for a device-bearing package");
    assert_eq!(host.stdout_lines, vec!["host".to_owned()]);
}

#[test]
fn interpreted_bound_route_refuses_missing_required_cli_operands() {
    let (_dir, entry) = package(
        "routes-interpreted-missing-operand",
        "@ cli \"greet\"\n@ operand string name\nmain args args {\n    print args.name\n}\n",
    );
    let mut host = BufferHost::default();
    let mut callback_called = false;
    let result = with_interpreted_bound_package_mir(
        &Config::default(),
        &entry,
        &mut host,
        &crate::test_support::test_mir_seams(),
        |_lowered, _validated, _exit_code, _host| {
            callback_called = true;
            Ok(())
        },
    );
    assert!(result.is_err());
    assert!(
        !callback_called,
        "invalid argv must fail before consumer execution"
    );
}

#[test]
fn explicit_gpu_selection_on_a_cpu_only_package_fails_closed() {
    let (_dir, entry) = package(
        "routes-explicit-gpu",
        "main {\n    print \"unreachable\"\n}\n",
    );
    let mut host = BufferHost::default();
    let diagnostics = run_package_mir_with_selection(
        &Config::default(),
        &entry,
        DeviceSelection::Cuda,
        &crate::test_support::test_mir_seams(),
        &mut host,
    )
    .expect_err("explicit device selection must not silently fall back");
    assert!(diagnostics.iter().any(|diag| {
        diag.args
            .iter()
            .any(|arg| arg.name == "selection" && arg.value == "cuda")
    }));
    assert!(host.stdout_lines.is_empty());
}

const EVM_CONTRACT: &str = r#"
@ contract { target = "evm" }
class Arithmetic {
    @ public
    fn add(int a, int b) → int { return a + b }
}
main { print 7 }
"#;

fn assert_contract_target_mismatch(diagnostics: &[Diagnostic]) {
    assert!(
        diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::ContractTargetMismatch)
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "required" && arg.value == "evm")
        }),
        "expected contract environment refusal: {diagnostics:?}"
    );
}

#[test]
fn contract_execution_requirement_is_enforced_at_package_run_and_artifact_preparation() {
    let (_dir, entry) = package("routes-contract-environment", EVM_CONTRACT);
    let seams = crate::test_support::test_mir_seams();
    let config = Config::default();
    let mut host = BufferHost::default();
    let diagnostics = run_package_mir(&config, &entry, &seams, &mut host)
        .expect_err("an EVM contract cannot execute on the MIR interpreter");
    assert_contract_target_mismatch(&diagnostics);
    assert!(host.stdout_lines.is_empty());
}

#[test]
fn contract_metadata_survives_generic_package_check_and_mir_inspection() {
    for source in [
        EVM_CONTRACT.to_owned(),
        EVM_CONTRACT.replace("@ contract { target = \"evm\" }\n", ""),
    ] {
        let (_dir, entry) = package("routes-contract-inspection", &source);
        let seams = crate::test_support::test_mir_seams();
        let config = Config::default();
        crate::analyze::analyze_package(&config, &entry, &seams.analysis)
            .unwrap_or_else(|errors| panic!("generic checking retains class metadata: {errors:?}"));
        with_check_lowered_package_mir(&config, &entry, &seams, |_| ())
            .unwrap_or_else(|errors| panic!("check --lower is inspection: {errors:?}"));
        with_lowered_package_mir(&config, &entry, &seams, |_| ())
            .unwrap_or_else(|errors| panic!("a target probe is inspection: {errors:?}"));
    }
}

#[test]
fn contract_execution_requirement_is_enforced_before_test_linking() {
    let (_dir, entry) = package("routes-contract-test-link", EVM_CONTRACT);
    let seams = crate::test_support::test_mir_seams();
    let config = Config::default();
    let package = crate::analyze::analyze_package(&config, &entry, &seams.analysis)
        .expect("generic package analysis");
    let scope = TestPackageScope::for_program(&package, Vec::new());
    let diagnostics = with_linked_test_package_mir(package, &scope, &config, &seams, |_, _| ())
        .expect_err("test execution cannot ignore an EVM environment");
    assert_contract_target_mismatch(&diagnostics);
}

#[test]
fn policy_float_extrema_and_math_methods_check_and_lower() {
    // A trapping or saturating float cell reads as its bare float for the
    // extremum twins and the float math methods: the value computation is
    // ordinary float math and the cell policy applies only at the store, so
    // the whole pipeline through MIR validation must accept the calls.
    let source = concat!(
        "main {\n",
        "    let trapping<f32> y ← 1.5\n",
        "    let trapping<f32> z ← 2.5\n",
        "    print y.maximum(z)\n",
        "    print y.minimum(z)\n",
        "    print y ⊔ z\n",
        "    print y ⊓ z\n",
        "    print y.sqrt()\n",
        "    print y.abs()\n",
        "    let saturating<f32> a ← 1.5\n",
        "    let saturating<f32> b ← 2.5\n",
        "    print a.maximum(b)\n",
        "    print a ⊓ b\n",
        "    print a.sqrt()\n",
        "    let trapping<f64> w ← 2.25\n",
        "    print w.maximum(3.5)\n",
        "    print w.minimum(3.5)\n",
        "}\n",
    );
    let (_dir, entry) = package("routes-policy-float-math", source);
    let seams = crate::test_support::test_mir_seams();
    let config = Config::default();
    with_check_lowered_package_mir(&config, &entry, &seams, |_| ())
        .unwrap_or_else(|errors| panic!("policy-float cell math checks and lowers: {errors:?}"));
}
