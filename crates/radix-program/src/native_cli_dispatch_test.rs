use radix_module::{codegen::Target, driver::Config};

#[test]
fn native_cli_default_build_dispatches_fixture() {
    const CHILD: &str = "RADIX_NATIVE_CLI_JIT_CHILD";
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fixture = root.join("corpus/reference/annotation/cli/cli.fab");
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_dev_locale_root()
        .with_library_home(root.join("native"));
    let seams = crate::test_support::test_mir_seams();
    if let Ok(args) = std::env::var(CHILD) {
        faber_cli::package::register_clif_runtime();
        let jit = config.with_clif_engine(radix_module::ClifEngine::Jit(
            radix_module::installed_clif_runtime().unwrap().clone(),
        ));
        let args = args.split('|').map(str::to_owned).collect::<Vec<_>>();
        let result =
            crate::emit::compile_package_clif_with_arguments(&jit, &fixture, &seams, &args);
        let Some(radix_module::Output::ClifJit(image)) = result.output else {
            panic!("JIT: {:?}", result.diagnostics);
        };
        use std::io::Write;
        println!("-- jit start --");
        std::io::stdout().flush().unwrap();
        let mut status = None;
        unsafe {
            (radix_module::installed_clif_host_ops()
                .unwrap()
                .run_with_arena)(args, &mut |arena| {
                status = Some((image.program.incipit())(arena.cast_mut()));
            });
        }
        assert_eq!(status, Some(0));
        println!("-- jit end --");
        return;
    }
    let result = crate::emit::compile_package_clif(&config, &fixture, &seams);
    let Some(radix_module::Output::ClifObject(object)) = result.output else {
        panic!("object: {:?}", result.diagnostics);
    };
    let dir = crate::test_support::test_temp_dir("native-cli-dispatch");
    let executable =
        crate::deprecated_io_rewrite_test::link_native_clif_test_object(&dir, &object.bytes);
    for (args, expected) in [
        (vec!["greet", "Ana"], "7\nSalve, Ana!\n"),
        (vec!["version"], "exemplum v0.1.0\n"),
        (vec!["g", "Ana"], "7\nSalve, Ana!\n"),
        (vec!["v"], "exemplum v0.1.0\n"),
        (
            vec!["greet", "Ana", "--verbose"],
            "7\nverbose\nSalve, Ana!\n",
        ),
        (
            vec!["--verbose", "greet", "Ana"],
            "7\nverbose\nSalve, Ana!\n",
        ),
    ] {
        let native = std::process::Command::new(&executable)
            .args(&args)
            .output()
            .unwrap();
        assert!(native.status.success(), "{args:?}: {native:?}");
        assert_eq!(native.stdout, expected.as_bytes(), "{args:?}");
        assert!(native.stderr.is_empty(), "{args:?}: {native:?}");
        let jit = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "native_cli_dispatch_test::native_cli_default_build_dispatches_fixture",
                "--nocapture",
            ])
            .env(CHILD, args.join("|"))
            .output()
            .unwrap();
        assert!(
            jit.status.success(),
            "{args:?}: {}\n{}",
            String::from_utf8_lossy(&jit.stdout),
            String::from_utf8_lossy(&jit.stderr)
        );
        assert!(jit.stderr.is_empty(), "{args:?}: {jit:?}");
        let stdout = String::from_utf8(jit.stdout).unwrap();
        let actual = stdout
            .split_once("-- jit start --\n")
            .unwrap()
            .1
            .split_once("-- jit end --\n")
            .unwrap()
            .0;
        assert_eq!(native.stdout, actual.as_bytes(), "{args:?}");
    }
    let unknown = std::process::Command::new(&executable)
        .arg("nonsense")
        .output()
        .unwrap();
    assert_eq!(unknown.status.code(), Some(64));
    assert!(unknown.stdout.is_empty());
    assert!(String::from_utf8_lossy(&unknown.stderr).contains("nonsense"));
}

#[test]
fn native_cli_object_refuses_unsupported_surface_and_builds_ordinary_program() {
    let dir = crate::test_support::test_temp_dir("native-cli-surface");
    let file = dir.join("main.fab");
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_dev_locale_root()
        .with_library_home(root.join("native"));
    let seams = crate::test_support::test_mir_seams();
    std::fs::write(
        &file,
        "@ cli \"tool\"\nmain args args exit 2 {}\n@ command \"greet\"\nfn greet() args args { print \"hi\" }\n",
    )
    .unwrap();
    let result = crate::emit::compile_package_clif(&config, &file, &seams);
    assert!(result.output.is_none());
    assert!(
        result.diagnostics.iter().any(|d| d.diagnostic_id()
            == Some(radix_module::diagnostics::DiagnosticId::PackageFeatureNotYet)),
        "{:?}",
        result.diagnostics
    );
    std::fs::write(&file, "main { print 42 }\n").unwrap();
    let result = crate::emit::compile_package_clif(&config, &file, &seams);
    assert!(
        matches!(result.output, Some(radix_module::Output::ClifObject(_))),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn native_cli_command_option_defaults_are_preserved() {
    let dir = crate::test_support::test_temp_dir("native-cli-defaults");
    let file = dir.join("main.fab");
    std::fs::write(
        &file,
        r#"
@ command "show"
@ option { binding = count, long = "count", type = int, coalesce = 7 }
@ option { binding = active, long = "active", type = bool, coalesce = true }
fn show() args args {
  print args.count
  print args.active
}
@ cli "tool"
main args args {}
"#,
    )
    .unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_dev_locale_root()
        .with_library_home(root.join("native"));
    let result =
        crate::emit::compile_package_clif(&config, &file, &crate::test_support::test_mir_seams());
    let Some(radix_module::Output::ClifObject(object)) = result.output else {
        panic!("{:?}", result.diagnostics)
    };
    let executable =
        crate::deprecated_io_rewrite_test::link_native_clif_test_object(&dir, &object.bytes);
    let output = std::process::Command::new(executable)
        .arg("show")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"7\ntrue\n");
    assert!(output.stderr.is_empty());
}

#[test]
fn native_cli_commands_with_identical_record_types_use_own_descriptors() {
    let dir = crate::test_support::test_temp_dir("native-cli-shared-record");
    let file = dir.join("main.fab");
    std::fs::write(
        &file,
        r#"
@ command "first"
@ option { binding = count, long = "first-count", type = int, coalesce = 7 }
fn first() args args { print args.count }
@ command "second"
@ option { binding = count, long = "second-count", type = int, coalesce = 9 }
fn second() args args { print args.count }
@ cli "tool"
main args args {}
"#,
    )
    .unwrap();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let config = Config::default()
        .with_target(Target::MirClif)
        .with_dev_locale_root()
        .with_library_home(root.join("native"));
    let result =
        crate::emit::compile_package_clif(&config, &file, &crate::test_support::test_mir_seams());
    let Some(radix_module::Output::ClifObject(object)) = result.output else {
        panic!("{:?}", result.diagnostics)
    };
    let executable =
        crate::deprecated_io_rewrite_test::link_native_clif_test_object(&dir, &object.bytes);
    for (name, expected) in [("first", "7\n"), ("second", "9\n")] {
        let output = std::process::Command::new(&executable)
            .arg(name)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, expected.as_bytes());
        assert!(output.stderr.is_empty());
    }
}
