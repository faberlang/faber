//! The reference negative-power case through the production CLIF JIT and host.

#[test]
fn negative_power_reference_clif_jit() {
    const CASE: &str =
        include_str!("../../../../corpus/reference/operator-group/numerus/potentia-negative-exponent.fab");
    const CHILD: &str = "FABER_NEGATIVE_POWER_CHILD";
    if std::env::var_os(CHILD).is_some() {
        faber_cli::package::register_clif_runtime();
        let session = crate::driver::Session::new(
            crate::driver::Config::default()
                .with_target(crate::codegen::Target::MirClif)
                .with_latin_locale()
                .with_dev_locale_root()
                .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
        );
        let source = CASE.split_once("+++ text stdout\n").unwrap().0;
        let result = crate::driver::compile(
            &session,
            "negative-power.fab",
            source,
            crate::driver::ModuleCompileRequest::default(),
        );
        assert!(result.success(), "compile: {:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("no JIT image")
        };
        // SAFETY: the production host provides the arena required by the image.
        unsafe {
            (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
                (output.program.incipit())(arena.cast_mut());
            });
        }
        panic!("negative exponent did not trap");
    }
    for _ in 0..3 {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["negative_power_reference_clif_jit", "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(70), "{stderr}");
        assert!(stderr.contains("integer power failed: negative exponent"), "{stderr}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert_eq!(stdout.strip_prefix("\nrunning 1 test\n"), Some("1024\n1\n0.5\n"), "{stdout:?}");
    }
}
