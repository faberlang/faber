#![cfg(feature = "lir")]
//! Regression coverage for emitting portable LIR from wide-integer corpus fixtures.

use std::path::PathBuf;
use std::process::{Command, Stdio};

#[test]
fn wide_integer_corpus_emits_valid_schema_one_lir() {
    let corpus = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../corpus");
    for fixture in [
        "reference/type/wide-int/wide-int.fab",
        "narrow-integer-widening/narrow-integer-widening/main.fab",
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_faber-bare"))
            .args(["emit", "--target", "lir"])
            .arg(corpus.join(fixture))
            .stdin(Stdio::null())
            .output()
            .expect("spawn faber emit");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8(output.stdout).expect("LIR output must be UTF-8");
        assert!(
            !stderr.contains("wide-int-width") && !stdout.contains("wide-int-width"),
            "{fixture}: wide-int-width refusal: {stderr}\n{stdout}"
        );
        assert!(
            output.status.success(),
            "{fixture}: emit failed: {stderr}\n{stdout}"
        );
        let payload = stdout
            .strip_prefix("+++ sexp lir\n")
            .expect("standalone LIR header");
        assert!(
            payload.contains("(schema 1)"),
            "{fixture}: missing schema 1"
        );
        let program = radix_lir::sexp::decode(payload).expect("decode LIR payload");
        radix_lir::validate(&program).expect("validate LIR payload");
        assert!(
            !program.functions.is_empty(),
            "{fixture}: no functions emitted"
        );
    }
}
