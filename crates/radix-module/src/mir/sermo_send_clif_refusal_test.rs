//! Regression tests for #12514: outbound `send<T>.sink()` on CLIF must fail
//! closed at compile time rather than silently discarding sent payloads.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session, compile};

const SINK_METHOD_REPRODUCER: &str = r#"+++
locale = "en"
+++
main {
    let _ ch ← call 'runtime:echo' ("hello")
    let _ out ← ch.send<string>()
    out.sink("extra")
    out.finish()
    mut int n ← 0
    for from ch.receive<string>().iterator() let msg { n ← n + 1 }
    assert n ≡ 2
}
"#;

const SINK_OPERATOR_REPRODUCER: &str = r#"+++
locale = "en"
+++
main {
    let _ ch ← call 'runtime:echo' ("hello")
    let _ out ← ch.send<string>()
    out ⇇ "extra"
    out.finish()
}
"#;

fn assert_clif_refuses_outbound_send(result: &crate::CompileResult, label: &str) {
    assert!(!result.success(), "{label}: outbound send must not silently compile");
    assert!(result.output.is_none(), "{label}: refused compile must emit no artifact");
    assert!(
        result.diagnostics.iter().any(|diagnostic| {
            diagnostic.code.as_deref() == Some("E1765")
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == "clif_runtime_call_not_yet")
                && diagnostic
                    .args
                    .iter()
                    .any(|arg| arg.name == "shape" && arg.value == "runtime call Sermo(Send)")
        }),
        "{label}: expected E1765 clif_runtime_call_not_yet for Sermo(Send), got {:?}",
        result.diagnostics
    );
}

#[test]
fn clif_object_and_jit_refuse_outbound_channel_send_instead_of_dropping_payloads() {
    faber_cli::package::register_clif_runtime();
    let object_session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );
    let jit_session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
    );

    for (label, source) in [
        ("sink-method", SINK_METHOD_REPRODUCER),
        ("sink-operator", SINK_OPERATOR_REPRODUCER),
    ] {
        let object = compile(&object_session, "sermo-send.fab", source, ModuleCompileRequest::default());
        assert_clif_refuses_outbound_send(&object, &format!("object:{label}"));

        let jit = compile(&jit_session, "sermo-send.fab", source, ModuleCompileRequest::default());
        assert_clif_refuses_outbound_send(&jit, &format!("jit:{label}"));
    }
}

#[test]
fn clif_jit_still_compiles_and_runs_outbound_flush_and_finish_without_send() {
    let source = r#"+++
locale = "en"
+++
main {
    let _ ch ← call 'runtime:echo' ("hello")
    let _ out ← ch.send<string>()
    out.flush()
    let status done ← out.finish()
    assert done ≡ status.done
    mut int n ← 0
    for from ch.receive<string>().iterator() let msg {
        assert msg.data ≡ "hello"
        n ← n + 1
    }
    assert n ≡ 1
}
"#;
    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
    );
    let result = compile(&session, "sermo-flush-finish.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "{:?}", result.diagnostics);
    let Some(crate::Output::ClifJit(image)) = result.output else {
        panic!("expected CLIF JIT image");
    };
    let mut status = None;
    // SAFETY: the registered runtime keeps the arena live for this call.
    unsafe {
        (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((image.program.incipit())(arena.cast_mut()));
        });
    }
    assert_eq!(status, Some(0));
}
