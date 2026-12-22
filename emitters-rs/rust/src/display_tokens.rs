//! Output tokens in generated Rust: the words a program prints for a
//! `bivalens`, the null value and a tuple head follow the module's locale.
//!
//! The Latin set keeps the existing generated text (the `faber::display`
//! helpers). Any other set emits inline string literals where the text is
//! built by generated code, and the `*_with` runtime variants (additive
//! siblings of the plain helpers) where a runtime helper prints.

use radix_codegen_shared::names::DisplayTokens;

/// Whether `tokens` is the Latin set, whose generated text is the plain helpers.
pub(crate) fn is_latin(tokens: &DisplayTokens) -> bool {
    *tokens == DisplayTokens::latin()
}

/// A Rust string literal for `word`.
pub(crate) fn literal(word: &str) -> String {
    format!("{word:?}")
}

/// `word` as the body of a `format!` template literal: braces are doubled.
pub(crate) fn template_body(word: &str) -> String {
    word.escape_debug()
        .to_string()
        .replace('{', "{{")
        .replace('}', "}}")
}

/// The extra call argument naming `tokens` for a `*_with` runtime variant; `ty`
/// is the spelled `DisplayTokens` runtime type.
pub(crate) fn runtime_arg(ty: &str, tokens: &DisplayTokens) -> String {
    format!(
        "&{ty} {{ true_: {}, false_: {}, none: {}, tuple: {} }}",
        literal(&tokens.true_),
        literal(&tokens.false_),
        literal(&tokens.none),
        literal(&tokens.tuple)
    )
}
