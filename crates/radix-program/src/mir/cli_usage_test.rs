use super::{CliPlanningMode, plan_cli_package};

#[test]
fn fixture_cli_usage_and_global_options() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/reference/annotation/cli/cli.fab");
    let analyze = || {
        crate::analyze::analyze_package(
            &radix_module::driver::Config::default(),
            &fixture,
            &crate::test_support::test_analysis_seams(),
        )
        .expect("analyze fixture")
    };
    for args in [
        vec!["greet", "Ana"],
        vec!["--verbose", "greet", "Ana"],
        vec!["greet", "Ana", "--verbose"],
        vec!["version"],
    ] {
        let mut package = analyze();
        let args = args.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        let plan = plan_cli_package(&mut package, &args, CliPlanningMode::Parsed)
            .unwrap_or_else(|errors| panic!("{args:?}: {errors:?}"));
        if args.iter().any(|arg| arg == "greet") {
            let verbose = args.iter().any(|arg| arg == "--verbose");
            let dispatch = plan.dispatch.as_ref().expect("command dispatch");
            let unit = package
                .nodes
                .values()
                .find(|node| node.path == dispatch.unit_path)
                .unwrap();
            let records = plan.entry_records.get(&dispatch.unit_path).unwrap();
            assert!(
                records.values().any(|fields| fields.iter().any(|field| unit
                    .analysis
                    .interner
                    .resolve(field.name)
                    == "verbose")),
                "{args:?}"
            );
            assert!(records.values().filter(|fields| fields.iter().any(|field| unit.analysis.interner.resolve(field.name) == "verbose")).all(|fields| fields.iter().any(|field| {
                unit.analysis.interner.resolve(field.name) == "verbose" &&
                matches!(&field.value, super::MirRuntimeRecordValue::Operand(super::MirOperand::Constant(super::MirConstant::Bool(value))) if *value == verbose)
            })), "{args:?}");
        }
    }
    for (args, name, expected) in [
        (vec!["greet"], "operand", "nomen"),
        (vec!["greet", "Ana", "--bogus"], "option", "--bogus"),
        (vec!["greet", "Ana", "extra"], "operand", "extra"),
        (vec!["greet", "--", "Ana", "extra"], "operand", "extra"),
    ] {
        let mut package = analyze();
        let args = args.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        let err = plan_cli_package(&mut package, &args, CliPlanningMode::Parsed)
            .err()
            .expect("usage error");
        assert_eq!(err.len(), 1);
        assert_eq!(err[0].issue(), Some("cli_argument_error"));
        assert_ne!(
            err[0].diagnostic_id,
            Some(radix_module::diagnostics::DiagnosticId::PackageMirCliSurfaceUnsupported)
        );
        assert!(
            err[0]
                .args
                .iter()
                .any(|arg| arg.name == name && arg.value == expected)
        );
        assert!(err[0].args.iter().any(
            |arg| arg.name == "usage" && arg.value == "Usage: exemplum greet [OPTIONS] <nomen>"
        ));
        assert!(
            err[0]
                .args
                .iter()
                .any(|arg| arg.name == "exit_class" && arg.value == "usage")
        );
    }
}

#[test]
fn corpus_cli_arguments_keep_usage_identity_and_negative_operand() {
    let root =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/cli-args");
    for (name, args) in [
        (
            "a-long-value-option-with-no-value-is-refused",
            vec!["--name"],
        ),
        ("a-short-value-option-with-no-value-is-refused", vec!["-n"]),
        ("a-missing-required-operand-is-refused", vec![]),
        (
            "a-non-numeric-integer-operand-is-refused",
            vec!["not-a-number"],
        ),
        (
            "an-extra-argument-after-an-operand-is-refused",
            vec!["first", "extra"],
        ),
        ("an-undeclared-long-option-is-refused", vec!["--nope"]),
        ("an-undeclared-short-option-is-refused", vec!["-z"]),
        (
            "an-unparsed-argument-for-the-root-entry-is-refused",
            vec!["extra"],
        ),
    ] {
        let mut package = crate::analyze::analyze_package(
            &radix_module::driver::Config::default(),
            &root.join(name).join("main.fab"),
            &crate::test_support::test_analysis_seams(),
        )
        .expect("analyze corpus case");
        let args = args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
        let errors = plan_cli_package(&mut package, &args, CliPlanningMode::Parsed)
            .err()
            .expect("usage error");
        assert_eq!(errors.len(), 1, "{name}: {errors:?}");
        assert_eq!(
            errors[0].diagnostic_id,
            Some(radix_module::diagnostics::DiagnosticId::PackageBuildFailed),
            "{name}"
        );
        assert_eq!(errors[0].issue(), Some("cli_argument_error"), "{name}");
    }
    let mut package = crate::analyze::analyze_package(
        &radix_module::driver::Config::default(),
        &root.join("a-negative-integer-operand-is-parsed/main.fab"),
        &crate::test_support::test_analysis_seams(),
    )
    .expect("analyze negative operand");
    let plan = plan_cli_package(&mut package, &["-7".to_owned()], CliPlanningMode::Parsed)
        .expect("negative operand must be accepted");
    assert!(
        plan.entry_records
            .values()
            .flat_map(|records| records.values())
            .flatten()
            .any(|field| matches!(
                field.value,
                super::MirRuntimeRecordValue::Operand(super::MirOperand::Constant(
                    super::MirConstant::Int(-7)
                ))
            ))
    );
    // Out-of-range integers reach operand conversion; unknown options remain errors.
    let dir = crate::test_support::test_temp_dir("cli-negative-options");
    std::fs::write(
        dir.join("main.fab"),
        r#"
@ cli "tool"
@ option verbose short "v" long "verbose" type bool
@ operand signed count
main args args {}
"#,
    )
    .unwrap();
    for (args, succeeds) in [
        (vec!["-v", "-7"], true),
        (vec!["-9223372036854775809"], false),
        (vec!["-z"], false),
    ] {
        let mut package = crate::analyze::analyze_package(
            &radix_module::driver::Config::default(),
            &dir,
            &crate::test_support::test_analysis_seams(),
        )
        .expect("analyze options and operand");
        let args = args.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
        let result = plan_cli_package(&mut package, &args, CliPlanningMode::Parsed);
        assert_eq!(result.is_ok(), succeeds, "{args:?}");
        if let Err(errors) = result {
            let name = if args[0] == "-z" { "option" } else { "operand" };
            assert!(
                errors[0].args.iter().any(|arg| arg.name == name),
                "{args:?}: {errors:?}"
            );
        }
    }
    let source = r#"
@ cli "tool"
@ option digit short "7" long "digit" type bool
@ operand signed count
main args args {}
"#;
    std::fs::write(dir.join("main.fab"), source).unwrap();
    let mut package = crate::analyze::analyze_package(
        &radix_module::driver::Config::default(),
        &dir,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("analyze numeric option");
    let result = plan_cli_package(&mut package, &["-7".into()], CliPlanningMode::Parsed)
        .err()
        .expect("numeric option takes precedence, leaving the operand missing");
    assert!(
        result[0]
            .args
            .iter()
            .any(|arg| arg.name == "operand" && arg.value == "count")
    );

    let source = r#"
@ cli "tool"
@ operand string word
main args args {}
"#;
    std::fs::write(dir.join("main.fab"), source).unwrap();
    let mut package = crate::analyze::analyze_package(
        &radix_module::driver::Config::default(),
        &dir,
        &crate::test_support::test_analysis_seams(),
    )
    .expect("analyze text operand");
    let result = plan_cli_package(&mut package, &["-7".into()], CliPlanningMode::Parsed)
        .err()
        .expect("numeric token is not a text operand without --");
    assert!(
        result[0]
            .args
            .iter()
            .any(|arg| arg.name == "option" && arg.value == "-7")
    );
}
