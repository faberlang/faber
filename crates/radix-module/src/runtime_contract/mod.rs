//! Runtime contract facade and reader-pack display-token adapter.
//!
//! Shared display, scalar, shape, and trap definitions live in
//! `radix-runtime-contract`; this module keeps their module-driver paths stable.
//! The local adapter copies canonical words from an already-loaded `LocalePack`
//! into owned `DisplayTokens` for analyzed output/runtime consumers. Missing
//! rows fall back independently to Latin; this is not diagnostic localization.
//! No pack is loaded or validated here, and there is no I/O or execution.
//! The result is a snapshot of the selected reader pack, not a live link to
//! later pack edits or a request to change runtime equality or parsing.

/// Shared runtime definitions; each re-exported module owns its own contract.
pub use radix_runtime_contract::{clif_cli, display, display_tokens, frame, instans, sparsa, tensor, trap};

use crate::locale::LocalePack;
use display_tokens::DisplayTokens;

/// Read the program-output tokens of `pack`.
///
/// `true`/`false`/`tuple` come from the `[keywords]` rows `verum`/`falsum`/
/// `iuncta`; `none` comes from the `[types]` row `nihil` (never the
/// `[keywords]` `nihil` value-literal alias). A missing row falls back to the
/// Latin word. Only the canonical spelling is copied; aliases are not output
/// spellings. The pack need not contain every row, and the returned tokens do
/// not borrow it. This function does not validate the pack or report errors.
/// A present empty canonical spelling stays empty: fallback tests row presence,
/// not spelling validity, distinctness, or whether the reader accepts that word.
#[must_use]
pub fn display_tokens_from_pack(pack: &LocalePack) -> DisplayTokens {
    let latin = DisplayTokens::latin();
    let keyword = |key: &str, fallback: String| {
        pack.keywords
            .get(key)
            .map_or(fallback, |row| row.canonical.clone())
    };
    DisplayTokens {
        true_: keyword("verum", latin.true_),
        false_: keyword("falsum", latin.false_),
        // Printed absence follows the type word; a value-literal alias can be
        // different and must not change the runtime display contract.
        none: pack
            .types
            .get("nihil")
            .map_or(latin.none, |row| row.canonical.clone()),
        tuple: keyword("iuncta", latin.tuple),
    }
}

#[cfg(test)]
#[path = "display_tokens_test.rs"]
mod display_tokens_tests;

#[cfg(test)]
#[path = "mod_test.rs"]
mod tests;
