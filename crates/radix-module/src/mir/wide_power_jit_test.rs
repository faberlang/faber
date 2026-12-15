#![cfg(feature = "private-tests")]
//! Production CLIF execution of checked wide powers and ordinary wrapping multiplication.

#[test]
fn wide_power_clif_jit_executes_checked_case() {
    const CASE: &str = include_str!("../../../../corpus/behavior/potentia-exponent/wide-power-checked/main.fab");
    if std::env::var_os("WIDE_POW_JIT_CHILD").is_some() {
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
            "wide-power.fab",
            source,
            crate::driver::ModuleCompileRequest::default(),
        );
        assert!(result.success(), "compile: {:?}", result.diagnostics);
        let Some(crate::Output::ClifJit(output)) = result.output else {
            panic!("no JIT image")
        };
        let mut status = None;
        // SAFETY: the registered production host supplies the live root arena to this image.
        unsafe {
            (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
                status = Some((output.program.incipit())(arena.cast_mut()));
            });
        }
        assert_eq!(status, Some(0));
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["wide_power_clif_jit_executes_checked_case", "--nocapture"])
        .env("WIDE_POW_JIT_CHILD", "1")
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let stdout = String::from_utf8_lossy(&output.stdout);
    let expected = CASE.split_once("+++ text stdout\n").unwrap().1;
    assert!(stdout.contains(expected), "{stdout}");
}
