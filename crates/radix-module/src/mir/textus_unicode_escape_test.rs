//! prior work, unit 2: the `\u{H…}` text escape decodes through the one
//! lexer decoder. The printed forms live in `corpus/behavior/textus/`; what
//! stays here is the reject half.

use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};

// prior work, ruling 2026-10-13: anything else after a backslash is a
// compile error, so as-written text with a backslash is spelled with the
// supported `\\` escape ("\\q" is the two characters backslash, q).
#[test]
fn unknown_escape_is_rejected_by_the_driver() {
    let session = Session::new(Config::default().with_latin_locale());
    let source = "incipit {\nnota \"\\q\"\n}\n";
    assert!(analyze_source(&session, "textus-unicode-escape.fab", source, AnalyzeRequest::default()).is_err());
}
