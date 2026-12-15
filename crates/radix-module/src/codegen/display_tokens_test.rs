//! The per-module display-token carrier on the HIR source backends
//!: the driver fills the module's own locale words, and a
//! backend built with an English table exposes it unchanged.

use super::display_tokens_for_module;
use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_codegen_shared::names::DisplayTokens;

fn english() -> DisplayTokens {
    DisplayTokens {
        true_: "true".to_owned(),
        false_: "false".to_owned(),
        none: "none".to_owned(),
        tuple: "tuple".to_owned(),
    }
}

#[test]
fn english_module_driver_path_fills_english_tokens() {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript),
    );
    let source = "+++\nlocale = \"en\"\n+++\nmain {\n    print true\n}\n";
    let unit = analyze_source(&session, "tokens.fab", source, AnalyzeRequest::default()).expect("analyzes");
    assert_eq!(display_tokens_for_module(&unit), english());
}

#[test]
fn latin_module_driver_path_fills_latin_tokens() {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript),
    );
    let source = "+++\nlocale = \"la\"\n+++\nincipit {\n    nota verum\n}\n";
    let unit = analyze_source(&session, "tokens.fab", source, AnalyzeRequest::default()).expect("analyzes");
    assert_eq!(display_tokens_for_module(&unit), DisplayTokens::latin());
}

#[test]
fn module_without_a_pack_fills_latin_tokens() {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirTypeScript),
    );
    let source = "incipit {\n    nota verum\n}\n";
    let unit = analyze_source(&session, "tokens.fab", source, AnalyzeRequest::default()).expect("analyzes");
    assert_eq!(display_tokens_for_module(&unit), DisplayTokens::latin());
}
