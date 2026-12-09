use super::*;
use radix::module::diagnostics::Severity;

fn error(phase: DiagnosticPhase) -> Diagnostic {
    Diagnostic::error("x").with_phase(phase)
}

#[test]
fn compiler_phase_errors_are_data_errors() {
    for phase in [
        DiagnosticPhase::Lex,
        DiagnosticPhase::Parse,
        DiagnosticPhase::Resolve,
        DiagnosticPhase::Lower,
        DiagnosticPhase::Typecheck,
        DiagnosticPhase::Analysis,
        DiagnosticPhase::Mir,
        DiagnosticPhase::Codegen,
    ] {
        assert_eq!(status_for_diagnostic(&error(phase)), DATA_ERROR, "{phase}");
    }
}

#[test]
fn class_values_are_the_sysexits_ones() {
    assert_eq!(
        [
            FAILURE,
            USAGE,
            DATA_ERROR,
            NO_INPUT,
            UNAVAILABLE,
            SOFTWARE,
            CANT_CREATE,
            CONFIG
        ],
        [1, 64, 65, 66, 69, 70, 73, 78]
    );
}

#[test]
fn read_failures_are_no_input_and_tool_errors_have_no_class() {
    assert_eq!(status_for_diagnostic(&error(DiagnosticPhase::Io)), NO_INPUT);
    assert_eq!(
        status_for_diagnostic(&error(DiagnosticPhase::Tool)),
        FAILURE
    );
}

#[test]
fn a_write_failure_is_cant_create_even_in_the_io_phase() {
    let err = std::io::Error::from(std::io::ErrorKind::PermissionDenied);
    let diag = write_diagnostic_error(std::path::Path::new("/out/a.rs"), &err);
    assert_eq!(diag.phase, DiagnosticPhase::Io);
    assert_eq!(
        diag.args
            .iter()
            .find(|arg| arg.name == "path")
            .map(|arg| arg.value.as_str()),
        Some("/out/a.rs")
    );
    assert_eq!(status_for_diagnostic(&diag), CANT_CREATE);
    let read = Diagnostic::io_error(std::path::Path::new("/in/a.fab"), &err);
    assert_eq!(status_for_diagnostic(&read), NO_INPUT);
}

#[test]
fn tagged_classes_map_to_their_statuses() {
    for (class, status) in [
        (CLASS_UNAVAILABLE, UNAVAILABLE),
        (CLASS_SOFTWARE, SOFTWARE),
        (CLASS_INTERNAL, SOFTWARE),
        (CLASS_CANT_CREATE, CANT_CREATE),
    ] {
        let diag = error(DiagnosticPhase::Tool).with_arg(CLASS_ARG, class);
        assert_eq!(status_for_diagnostic(&diag), status, "{class}");
    }
}

#[test]
fn an_internal_refusal_is_a_software_failure_not_unavailable() {
    let internal = error(DiagnosticPhase::Tool).with_arg(CLASS_ARG, CLASS_INTERNAL);
    assert_eq!(status_for_diagnostic(&internal), SOFTWARE);
    let unavailable = error(DiagnosticPhase::Tool).with_arg(CLASS_ARG, CLASS_UNAVAILABLE);
    assert_eq!(status_for_diagnostic(&unavailable), UNAVAILABLE);
}

#[test]
fn a_tagged_diagnostic_takes_its_class() {
    assert_eq!(status_for_diagnostic(&config_diagnostic_error("x")), CONFIG);
    assert_eq!(status_for_diagnostic(&usage_diagnostic_error("x")), USAGE);
}

#[test]
fn a_diagnostic_naming_a_manifest_file_is_config() {
    let diag = error(DiagnosticPhase::Tool).with_file("/pkg/faber.toml");
    assert_eq!(status_for_diagnostic(&diag), CONFIG);
    let other = error(DiagnosticPhase::Tool).with_file("/pkg/main.fab");
    assert_eq!(status_for_diagnostic(&other), FAILURE);
}

#[test]
fn run_diagnostics_leave_back_end_phases_to_the_program() {
    for phase in [DiagnosticPhase::Mir, DiagnosticPhase::Codegen] {
        assert_eq!(status_for_run_diagnostic(&error(phase)), FAILURE, "{phase}");
    }
    assert_eq!(
        status_for_run_diagnostic(&error(DiagnosticPhase::Analysis)),
        DATA_ERROR
    );
    assert_eq!(
        status_for_run_diagnostic(&config_diagnostic_error("x")),
        CONFIG
    );
}

#[test]
fn warnings_do_not_classify_a_failure() {
    let warning = error(DiagnosticPhase::Analysis).with_severity(Severity::Warning);
    assert_eq!(status_for_diagnostics(&[warning]), FAILURE);
}

#[test]
fn a_set_takes_usage_then_config_then_data() {
    let data = error(DiagnosticPhase::Analysis);
    let config = config_diagnostic_error("x");
    let usage = usage_diagnostic_error("x");
    assert_eq!(status_for_diagnostics(&[data.clone()]), DATA_ERROR);
    assert_eq!(
        status_for_diagnostics(&[data.clone(), config.clone()]),
        CONFIG
    );
    assert_eq!(status_for_diagnostics(&[data, config, usage]), USAGE);
}

#[test]
fn a_refused_compile_defaults_to_data_error() {
    assert_eq!(status_for_compile_failure(&[]), DATA_ERROR);
    assert_eq!(
        status_for_compile_failure(&[error(DiagnosticPhase::Tool)]),
        DATA_ERROR
    );
    assert_eq!(
        status_for_compile_failure(&[config_diagnostic_error("x")]),
        CONFIG
    );
}

#[test]
fn a_diagnostic_naming_a_missing_target_is_unavailable_in_any_phase() {
    for issue in [
        "target_unavailable",
        "package_target_unavailable",
        "target_not_in_this_build",
    ] {
        for phase in [DiagnosticPhase::Codegen, DiagnosticPhase::Tool] {
            let diag = error(phase).with_arg("issue", issue);
            assert_eq!(status_for_diagnostic(&diag), UNAVAILABLE, "{issue} {phase}");
        }
    }
}

#[test]
fn a_set_with_a_read_failure_and_source_errors_keeps_the_source_class() {
    let read = error(DiagnosticPhase::Io);
    let data = error(DiagnosticPhase::Analysis);
    assert_eq!(status_for_diagnostics(&[read.clone()]), NO_INPUT);
    assert_eq!(status_for_diagnostics(&[read, data]), DATA_ERROR);
}

#[test]
fn kir_device_capability_unavailable_and_locale_refusals_classify_consistently() {
    use radix::module::diagnostics::DiagnosticId;

    for unavailable_id in [
        DiagnosticId::DeviceUnavailable,
        DiagnosticId::DeviceNoneAdmitted,
        DiagnosticId::CodegenTargetUnavailable,
        DiagnosticId::TargetUnavailable,
    ] {
        let diag = Diagnostic::from_id_bridged_with_message(unavailable_id, "missing runtime")
            .with_phase(DiagnosticPhase::Tool);
        assert_eq!(
            status_for_diagnostic(&diag),
            UNAVAILABLE,
            "{unavailable_id:?}"
        );
        assert_eq!(
            status_for_run_diagnostic(&diag),
            UNAVAILABLE,
            "{unavailable_id:?}"
        );
    }

    for capability_id in [
        DiagnosticId::CodegenUnsupportedNotYet,
        DiagnosticId::DeviceUnsupported,
        DiagnosticId::DeviceUnsupportedNotYet,
        DiagnosticId::DeviceDescriptorInvalid,
        DiagnosticId::TrainingRecordGradientSlotNotYet,
        DiagnosticId::KernelTargetRequirementsNotMet,
    ] {
        for phase in [
            DiagnosticPhase::Tool,
            DiagnosticPhase::Mir,
            DiagnosticPhase::Codegen,
        ] {
            let diag = Diagnostic::from_id_bridged_with_message(capability_id, "unsupported")
                .with_phase(phase);
            assert_eq!(
                status_for_diagnostic(&diag),
                DATA_ERROR,
                "{capability_id:?} {phase}"
            );
            assert_eq!(
                status_for_run_diagnostic(&diag),
                DATA_ERROR,
                "{capability_id:?} {phase}"
            );
        }
    }

    let internal = Diagnostic::from_id_bridged_with_message(DiagnosticId::DeviceInternal, "bug")
        .with_phase(DiagnosticPhase::Tool);
    assert_eq!(status_for_diagnostic(&internal), SOFTWARE);
    assert_eq!(status_for_run_diagnostic(&internal), SOFTWARE);

    for locale_id in [
        DiagnosticId::LibraryLocalePackLoadFailed,
        DiagnosticId::InvalidId,
        DiagnosticId::LoadFailed,
        DiagnosticId::NoRoot,
        DiagnosticId::NotAString,
        DiagnosticId::OutsideRoot,
        DiagnosticId::Unresolved,
    ] {
        let diag = Diagnostic::from_id_bridged_with_message(locale_id, "locale failure")
            .with_phase(DiagnosticPhase::Lex);
        assert_eq!(status_for_diagnostic(&diag), CONFIG, "{locale_id:?}");
        assert_eq!(status_for_run_diagnostic(&diag), CONFIG, "{locale_id:?}");
        assert_eq!(status_for_compile_failure(&[diag]), CONFIG, "{locale_id:?}");
    }

    for issue in ["frontmatter_locale_type", "locale_pack_missing"] {
        let diag = Diagnostic::from_id_bridged_with_message(
            DiagnosticId::PackageBuildFailed,
            "bad frontmatter locale",
        )
        .with_arg("issue", issue);
        assert_eq!(status_for_diagnostic(&diag), CONFIG, "{issue}");
        assert_eq!(status_for_run_diagnostic(&diag), CONFIG, "{issue}");
        assert_eq!(status_for_compile_failure(&[diag]), CONFIG, "{issue}");
    }
}

#[test]
fn invalid_frontmatter_locale_values_classify_as_config_in_single_file_and_package_routes() {
    let dir = tempfile::tempdir().expect("tempdir");
    for (name, source) in [
        (
            "unknown_locale.fab",
            "+++ toml\nlocale = \"xx-Fake\"\n\n+++ faber\nmain {}\n",
        ),
        (
            "numeric_locale.fab",
            "+++ toml\nlocale = 42\n\n+++ faber\nmain {}\n",
        ),
    ] {
        let single_path = dir.path().join(name);
        std::fs::write(&single_path, source).expect("write single file");
        let config =
            crate::package::default_config_with_locale(radix::module::codegen::Target::HirRust)
                .expect("default config");
        let session = radix::module::driver::Session::new(config.clone());
        let single_result = radix::module::driver::compile(
            &session,
            &single_path.display().to_string(),
            source,
            radix::module::driver::ModuleCompileRequest::default(),
        );
        assert!(single_result.output.is_none(), "{name} single must fail");
        assert_eq!(
            status_for_compile_failure(&single_result.diagnostics),
            CONFIG,
            "{name} single: {:?}",
            single_result.diagnostics
        );
        assert_eq!(
            status_for_diagnostics(&single_result.diagnostics),
            CONFIG,
            "{name} single: {:?}",
            single_result.diagnostics
        );

        let pkg_dir = dir.path().join(format!("pkg-{name}"));
        let src_dir = pkg_dir.join("src");
        std::fs::create_dir_all(&src_dir).expect("mkdir src");
        std::fs::write(
            pkg_dir.join("faber.toml"),
            "[package]\nname = \"bad-fm\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n",
        )
        .expect("write manifest");
        std::fs::write(src_dir.join("main.fab"), source).expect("write pkg entry");
        let (pkg_result, _) = crate::package::compile_package_input(
            &[pkg_dir.display().to_string()],
            true,
            radix::module::codegen::Target::HirRust,
            None,
            None,
            None,
            &radix::module::driver::DiagnosticPolicy::default(),
            crate::package::KernelPolicy::default(),
        );
        assert!(pkg_result.output.is_none(), "{name} package must fail");
        assert_eq!(
            status_for_compile_failure(&pkg_result.diagnostics),
            CONFIG,
            "{name} package: {:?}",
            pkg_result.diagnostics
        );
        assert_eq!(
            status_for_diagnostics(&pkg_result.diagnostics),
            CONFIG,
            "{name} package: {:?}",
            pkg_result.diagnostics
        );
    }
}
