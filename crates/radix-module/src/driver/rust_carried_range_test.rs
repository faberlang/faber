//! Rust reference regression coverage through source analysis and emission.
use super::{Config, ModuleCompileRequest, Session, compile};
use crate::{codegen::Target, diagnostics::DiagnosticId};

fn fixture(path: &str) -> String {
    std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../corpus/reference")
            .join(path),
    )
    .unwrap()
}

fn rust_compile(path: &str, source: &str) -> super::CompileResult {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirRust)
            .with_dev_locale_root(),
    );
    compile(&session, path, source, ModuleCompileRequest::default())
}

#[test]
fn rust_carried_range_reference_emits_guard_before_body() {
    let path = "concept/range-head-sugar-en/invalid-carried-aligned-length.fab";
    let source = fixture(path);
    let result = rust_compile(path, &source);
    assert!(result.success(), "{:?}", result.diagnostics);
    let code = crate::services::output_code(result.output.unwrap());
    let initial = code.find("let mut l_acc").unwrap();
    let first = code.find("bound(9)").unwrap();
    let second = code.find("bound(2)").unwrap();
    let guard = code.find("faber::Trap::Lockstep").unwrap();
    let body = code.find("faber::exact::div(").unwrap();
    assert!(initial < first && first < second && second < guard && guard < body, "{code}");
    assert!(code.contains("l_acc = faber::exact::store::<i64>"), "{code}");
    let binary = crate::backend_smoke::compile_emitted_rust_binary(&code, "carried-range-reference");
    let run = std::process::Command::new(&binary)
        .output()
        .expect("run emitted Rust");
    assert_eq!(run.status.code(), Some(70), "{run:?}");
    assert_eq!(String::from_utf8_lossy(&run.stdout), "bound 9\nbound 2\n");
    assert!(
        String::from_utf8_lossy(&run.stderr).contains("iteration sources must have equal length"),
        "{run:?}"
    );

    // The same admitted fold can complete, rather than only trapping on entry.
    let equal = source
        .replace("exclusive bound(2) carry", "exclusive bound(9) step 2 carry")
        .replace("(10 * acc + i + j) / (i - i)", "10 * acc + i + j");
    let equal_result = rust_compile(path, &equal);
    assert!(equal_result.success(), "{:?}", equal_result.diagnostics);

    // More complex bodies are still refused by the Rust leaf, not silently miscompiled.
    let complex = source.replace("return (10 * acc", "let int tmp ← 1\n        return (10 * acc");
    let refused = rust_compile(path, &complex);
    assert!(refused.output.is_none());
    assert!(
        refused
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::ReductionCarryTargetUnsupportedNotYet)),
        "{:?}",
        refused.diagnostics
    );
}

#[test]
fn rust_reference_refusals_keep_their_pinned_diagnostics() {
    for (path, id) in [
        (
            "concept/reducta-range-en/reducta-lockstep-implied-range-source.fab",
            DiagnosticId::ReductionLockstepUnsupported,
        ),
        (
            "concept/reducta-range-la/reducta-lockstep-range-source.fab",
            DiagnosticId::ReductionLockstepUnsupported,
        ),
        ("method/tensor/hypot-elementwise.fab", DiagnosticId::CodegenUnsupportedNotYet),
    ] {
        let result = rust_compile(path, &fixture(path));
        assert!(result.output.is_none());
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.is_error() && d.diagnostic_id == Some(id)),
            "{path}: {:?}",
            result.diagnostics
        );
    }
}
