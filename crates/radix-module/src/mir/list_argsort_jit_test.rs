#![cfg(all(feature = "private-tests", feature = "mir-clif"))]

#[test]
fn list_argsort_executes_on_clif_jit() {
    let source = r#"+++
locale = "en"
+++
fn verify() → signed {
    let list<signed> xs ← [30, 10, 20, 10]
    let list<signed> indices ← xs.argsort()
    let list<signed> descending ← xs.argsort<via desc>()
    let list<signed> vacant ← []
    let list<signed> a ← vacant.argsort()
    let list<signed> b ← vacant.argsort<via desc>()
    if indices[0] ≢ 1 or indices[1] ≢ 3 or indices[2] ≢ 2 or indices[3] ≢ 0 { return 1 }
    if descending[0] ≢ 0 or descending[1] ≢ 2 or descending[2] ≢ 1 or descending[3] ≢ 3 { return 2 }
    if xs[0] ≢ 30 or xs[1] ≢ 10 or xs[2] ≢ 20 or xs[3] ≢ 10 { return 3 }
    if a.length() ≢ 0 or b.length() ≢ 0 { return 4 }
    return 0
}
main {
    let signed result ← verify()
    let list<signed> guard ← [0]
    let signed check ← guard[result]
}
"#;
    faber_cli::package::register_clif_runtime();
    let session = crate::Session::new(
        crate::Config::default()
            .with_target(crate::Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
    );
    let result =
        crate::driver::compile(&session, "argsort.fab", source, crate::driver::ModuleCompileRequest::default());
    let Some(crate::Output::ClifJit(output)) = result.output else {
        panic!("JIT compilation failed: {:?}", result.diagnostics);
    };
    let mut status = None;
    unsafe {
        (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((output.program.incipit())(arena.cast_mut()));
        });
    }
    assert_eq!(status, Some(0));
}
