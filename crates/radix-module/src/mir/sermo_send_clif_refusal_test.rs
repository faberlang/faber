//! Regression tests for prior work / prior work: outbound `send<T>.sink()` and `out ⇇ ...`
//! on CLIF must deliver sent frames on `runtime:echo` instead of silently dropping them,
//! and must compile both object and JIT artifacts.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session, compile};

const SINK_METHOD_ECHO_PROGRAM: &str = r#"+++
locale = "en"
+++
main {
    let _ ch ← call 'runtime:echo' ("hello")
    let _ out ← ch.send<string>()
    out.sink("extra")
    let status done ← out.finish()
    assert done ≡ status.done
    mut signed n ← 0
    for from ch.receive<string>().iterator() let msg {
        if n ≡ 0 {
            assert msg.data ≡ "hello"
        } else {
            assert msg.data ≡ "extra"
        }
        n ← n + 1
    }
    assert n ≡ 2
}
"#;

const SINK_OPERATOR_ECHO_PROGRAM: &str = r#"+++
locale = "en"
+++
main {
    let _ ch ← call 'runtime:echo' ("hello")
    let _ out ← ch.send<string>()
    out ⇇ "extra"
    out.finish()
    mut signed n ← 0
    for from ch.receive<string>().iterator() let msg {
        if n ≡ 0 {
            assert msg.data ≡ "hello"
        } else {
            assert msg.data ≡ "extra"
        }
        n ← n + 1
    }
    assert n ≡ 2
}
"#;

const SINK_VALUE_ECHO_PROGRAM: &str = r#"+++
locale = "en"
+++
fn count_items(channel s) → signed {
    mut signed n ← 0
    for from s.receive<string>().iterator() let item {
        if n ≡ 0 {
            assert item.data ≡ "salve"
        } else {
            assert item.data ≡ "ping"
        }
        n ← n + 1
    }
    return n
}

main {
    let channel s ← call 'runtime:echo' ("salve")
    let send<value> outbound ← s.send<value>()
    outbound.sink("ping")
    outbound.finish()
    assert count_items(s) ≡ 2
    let channel second ← call 'runtime:echo' ("vale")
    let frame<string> ∪ none first ← second.receive<string>().get()
    assert first!data ≡ "vale"
}
"#;

const SINK_AFTER_FINISH_PROGRAM: &str = r#"+++
locale = "en"
+++
main {
    let channel s ← call 'runtime:echo' ("salve")
    let send<string> m ← s.send<string>()
    let status closed ← m.finish()
    assert closed ≡ status.done
    m.sink("late")
}
"#;

fn run_clif_jit_source(name: &str, source: &str) -> i32 {
    faber_cli::package::register_clif_runtime();
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root()
            .with_clif_engine(crate::ClifEngine::Jit(crate::installed_clif_runtime().unwrap().clone())),
    );
    let result = compile(&session, name, source, ModuleCompileRequest::default());
    assert!(result.success(), "{name}: {:?}", result.diagnostics);
    let Some(crate::Output::ClifJit(image)) = result.output else {
        panic!("{name}: expected CLIF JIT image");
    };
    let mut status = None;
    // SAFETY: the registered runtime keeps the arena live for this call.
    unsafe {
        (crate::installed_clif_host_ops().unwrap().run_with_arena)(Vec::new(), &mut |arena| {
            status = Some((image.program.incipit())(arena.cast_mut()));
        });
    }
    status.expect("JIT entry returned a status")
}

#[test]
fn clif_object_and_jit_deliver_outbound_channel_sends_on_runtime_echo() {
    faber_cli::package::register_clif_runtime();
    let object_session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_dev_locale_root(),
    );

    for (label, source) in [
        ("sink-method", SINK_METHOD_ECHO_PROGRAM),
        ("sink-operator", SINK_OPERATOR_ECHO_PROGRAM),
        ("sink-value", SINK_VALUE_ECHO_PROGRAM),
    ] {
        let object = compile(&object_session, "sermo-send.fab", source, ModuleCompileRequest::default());
        assert!(object.success(), "object:{label}: {:?}", object.diagnostics);
        assert!(matches!(object.output, Some(crate::Output::ClifObject(_))));

        assert_eq!(run_clif_jit_source(&format!("{label}.fab"), source), 0);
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
    mut signed n ← 0
    for from ch.receive<string>().iterator() let msg {
        assert msg.data ≡ "hello"
        n ← n + 1
    }
    assert n ≡ 1
}
"#;
    assert_eq!(run_clif_jit_source("sermo-flush-finish.fab", source), 0);
}

#[test]
fn clif_jit_traps_on_outbound_send_after_finish() {
    const CHILD: &str = "FABER_TEST_CLIF_SERMO_SEND_CLOSED";
    if std::env::var(CHILD).is_ok() {
        let _ = run_clif_jit_source("sermo-send-closed.fab", SINK_AFTER_FINISH_PROGRAM);
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "mir::sermo_send_clif_refusal_test::clif_jit_traps_on_outbound_send_after_finish",
        ])
        .env(CHILD, "1")
        .output()
        .expect("spawn closed send-half test");
    assert_eq!(
        output.status.code(),
        Some(i32::from(radix_runtime_contract::trap::exit_class(
            radix_runtime_contract::trap::TrapKind::ProgramLogic
        ))),
        "{output:?}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(radix_runtime_contract::trap::text::SERMO_SEND_HALF_CLOSED),
        "{stderr:?}"
    );
}
