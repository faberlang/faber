//! Cross-check `faber-emit-ts` emitted runtime helpers and embedded `@faber/runtime`
//! against `radix-runtime-contract`.

use std::io::Write;
use std::process::{Command, Stdio};

#[test]
fn emitted_ts_carries_every_registered_fault_code() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faber-emit-ts"))
        .arg("emit")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faber-emit-ts");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(include_bytes!("portable/float-param.hir"))
        .unwrap();
    let out = child.wait_with_output().expect("wait faber-emit-ts");
    assert!(
        out.status.success(),
        "emit failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let emitted = String::from_utf8(out.stdout).expect("utf-8 output");

    let mut missing = Vec::new();
    for entry in radix_runtime_contract::fault_codes::FAULT_CODES {
        if radix_runtime_contract::trap::fault_code_kind(entry.code).is_some()
            && !emitted.contains(entry.code)
        {
            missing.push(entry.code);
        }
    }
    assert!(
        missing.is_empty(),
        "emitted TypeScript abort table is missing registered fault codes: {missing:?}"
    );
}

#[test]
fn embedded_ts_runtime_exports_console_and_io_fault() {
    let index = include_str!("../runtime/index.ts");
    let console = include_str!("../runtime/console.ts");
    assert!(index.contains("export * as console from \"./console.ts\""));
    assert!(index.contains("export type { IoFault } from \"./console.ts\""));
    assert!(console.contains("export function writeLine("));
}
