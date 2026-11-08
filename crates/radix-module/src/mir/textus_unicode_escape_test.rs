//! Need, unit 2: the `\u{H…}` text escape decodes through the one
//! lexer decoder. The printed forms live in `corpus/behavior/textus/`; what
//! stays here is the reject half.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, run_source};

// Need, ruling 2026-10-13: anything else after a backslash is a
// compile error, so as-written text with a backslash is spelled with the
// supported `\\` escape ("\\q" is the two characters backslash, q).
#[test]
fn unknown_escape_is_rejected_by_the_runner() {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    let source = String::from("incipit {\nnota \"\\q\"\n}\n");
    let mut host = BufferHost::default();
    assert!(run_source(&session, "textus-unicode-escape.fab", &source, &mut host).is_err());
}
