//! Cross-check `faber-emit-ts` emitted runtime helpers and embedded `@faber/runtime`
//! against `radix-runtime-contract`.

use std::io::Read;

use faber_emitter_api::{EmitterRequest, InProcessEmitter};

#[test]
fn emitted_ts_carries_every_registered_fault_code() {
    let mut fixture = String::new();
    flate2::read::GzDecoder::new(include_bytes!("portable/float-param.hir.gz").as_slice())
        .read_to_string(&mut fixture)
        .expect("decompress gzip fixture");
    let out = faber_emit_ts::PLUGIN
        .execute(EmitterRequest::emit_document(&fixture))
        .expect("emit faber-emit-ts");
    let emitted = String::from_utf8(out.bytes).expect("utf-8 output");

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
