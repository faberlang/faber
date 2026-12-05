#![cfg(feature = "hir-go")]

//! Go output for the byte-window endian recovery cases.
//!
//! A `list<b8> ↦ <uint> via le|be` whose window is the wrong width takes its
//! inline `⊥` value (or the failure frame's error channel) instead of a bare
//! panic, and the generated program still builds and prints the pinned stdout.

use radix_module::codegen::Target;
use radix_module::program::compile_cli_source;

const RECOVERY: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../corpus/reference/conversio/bits/endian-recovery.fab"
));
const RECOVERY_SCOPE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../corpus/reference/conversio/bits/endian-recovery-scope.fab"
));

fn compile_go(source: &str) -> String {
    let result = compile_cli_source("endian-recovery.fab", source, Target::HirGo);
    assert!(
        result.success(),
        "{:?}",
        result
            .diagnostics
            .iter()
            .map(|diagnostic| diagnostic.diagnostic_id)
            .collect::<Vec<_>>()
    );
    let Some(radix_module::Output::Go(output)) = result.output else {
        panic!("expected Go output");
    };
    output.code
}

fn run_go(code: &str) -> String {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../target/go-endian-recovery-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("go.mod"), "module test\n\ngo 1.22\n").unwrap();
    std::fs::write(dir.join("main.go"), code).unwrap();
    let run = std::process::Command::new("go")
        .args(["run", "."])
        .current_dir(&dir)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(run.status.success(), "{}\n{code}", String::from_utf8_lossy(&run.stderr));
    String::from_utf8(run.stdout).expect("utf8 stdout")
}

#[test]
fn endian_recovery_cases_take_their_fallback_and_build() {
    for (source, expected) in [(RECOVERY, "7\ncaught\n"), (RECOVERY_SCOPE, "9\n42\ncaught\n")] {
        let code = compile_go(source);
        assert!(
            !code.contains("strconv"),
            "a byte-window endian conversion is not a text parse: {code}"
        );
        assert_eq!(run_go(&code), expected, "{code}");
    }
}
