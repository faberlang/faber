#![cfg(feature = "private-tests")]
//! The real conversion pipeline keeps bounded-buffer trap text in sync.
use radix_module::{Output, Target, program::compile_cli_source};

const TEXT: &str =
    include_str!("../../../corpus/behavior/bounded-textus/store-over-the-bound-traps-with-the-carrier-text/main.fab");
const ASCII: &str =
    include_str!("../../../corpus/behavior/bounded-string-conversio/ascii-shrink-conversion-trap/main.fab");

#[cfg(feature = "mir-clif")]
#[test]
fn bounded_trap_text_clif_ascii_and_text() {
    for (fixture, message) in [
        (ASCII, "ascii to bounded ascii conversion failed"),
        (TEXT, "text to bounded text conversion failed"),
    ] {
        let source = fixture
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("\n+++ text stdout")
            .unwrap()
            .0;
        let result = compile_cli_source("bounded-trap.fab", source, Target::MirClif);
        let Some(Output::ClifObject(output)) = result.output else {
            panic!("{:?}", result.diagnostics)
        };
        assert!(
            output
                .bytes
                .windows(message.len())
                .any(|bytes| bytes == message.as_bytes()),
            "CLIF object missing {message}"
        );
    }
}
