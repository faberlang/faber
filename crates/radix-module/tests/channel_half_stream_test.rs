#![cfg(feature = "private-tests")]
//! Generated Rust must trap with the closed send-half wording, not a `FrameError` dump.

#[test]
fn channel_half_stream_rust_emits_the_contract_traps() {
    use radix_module::{Output, Target, program::compile_cli_source};

    let flush = include_str!(
        "../../../corpus/behavior/sermo-half-stream/flush-after-finish-reports-the-closed-send-half/main.fab"
    );
    let send = include_str!("../../../corpus/behavior/sermo-half-stream/sink-after-finish-traps/main.fab");
    let send_operator = send.replace("m.sink(\"value\")", "m ⇇ \"value\"");
    for (source, call, message) in [
        (flush, "meus_flush", "channel flush after closed send half"),
        (send, "meus_sink", "send half-stream is closed"),
        (&send_operator, "meus_sink", "send half-stream is closed"),
    ] {
        let result = compile_cli_source("closed-send-half.fab", source, Target::HirRust);
        let Some(Output::Rust(output)) = result.output else {
            panic!("Rust: {:?}", result.diagnostics);
        };
        let code = output.code;
        assert!(code.contains(&format!("faber::trap::require(faber::frame::{call}(")), "{code}");
        assert!(code.contains(&format!(").is_ok(), faber::Trap::Other({message:?}))")), "{code}");
    }
}
