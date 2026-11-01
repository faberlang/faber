//! Program-level display-token table and the per-function index into it.
//!
//! Output words — the `bivalens` spellings, the null value, the tuple head —
//! depend on the reader locale of the file a print site was written in;
//! [`DisplayTokens`] (from the runtime contract) carries one locale's words.
//! This module owns the MIR side table: a deduplicated table of token sets
//! plus, for every function that directly holds a diagnostic or formatting
//! runtime call (or is the explicit entry function), the set it prints
//! through.
//!
//! Boundary: `radix-mir-lower` records one entry per attributed function
//! while lowering its file; package linking merges unit tables with
//! remapped function ids ([`MirDisplayTokens::absorb`]); the table rides
//! the FMIR image and the validation context; the MIR runner reads
//! [`MirDisplayTokens::for_function`] when rendering output. A function
//! with no entry (for example a library-linked function) falls back to the
//! Latin tokens.

use crate::MirFunctionId;
use handroll::FxHashMap;
use radix_runtime_contract::display_tokens::DisplayTokens;

/// Index into [`MirDisplayTokens::tokens`]. Stable within one table; the
/// owning table's `absorb` remaps ids when units merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DisplayTokensId(pub u32);

/// Deduplicated token table plus the id each attributed function uses.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MirDisplayTokens {
    /// The distinct token sets, in first-use order — one per locale in the
    /// program, so a handful of entries at most.
    pub tokens: Vec<DisplayTokens>,
    /// The token set each attributed function prints through. An absent
    /// function has no print attribution (not an error); readers fall back
    /// to a default locale.
    pub by_function: FxHashMap<MirFunctionId, DisplayTokensId>,
}

impl MirDisplayTokens {
    /// Id of `tokens`, appending it when the table does not hold it yet.
    ///
    /// The table holds one entry per distinct locale in the program (a handful),
    /// so the index always fits `u32`; the conversion saturates rather than panics.
    pub fn intern(&mut self, tokens: &DisplayTokens) -> DisplayTokensId {
        let index = self
            .tokens
            .iter()
            .position(|existing| existing == tokens)
            .unwrap_or_else(|| {
                self.tokens.push(tokens.clone());
                self.tokens.len() - 1
            });
        DisplayTokensId(u32::try_from(index).unwrap_or(u32::MAX))
    }

    /// Record that `function` prints through `tokens`. Later calls for the
    /// same function overwrite the earlier attribution; lowering assigns at
    /// most once per function, so an overwrite would signal a producer bug.
    pub fn assign(&mut self, function: MirFunctionId, tokens: &DisplayTokens) {
        let id = self.intern(tokens);
        self.by_function.insert(function, id);
    }

    /// Absorb `other`: its entries join this table (deduplicated), its
    /// token ids are remapped to this table, and its function ids pass
    /// through `map_function` (the merged program's id shift). A function
    /// already present keeps its own id.
    pub fn absorb(&mut self, other: &Self, map_function: impl Fn(MirFunctionId) -> MirFunctionId) {
        let remap = other
            .tokens
            .iter()
            .map(|tokens| self.intern(tokens))
            .collect::<Vec<_>>();
        for (function, id) in &other.by_function {
            if let Some(mapped) = remap.get(id.0 as usize) {
                self.by_function
                    .entry(map_function(*function))
                    .or_insert(*mapped);
            }
        }
    }

    /// The tokens a function prints through, when it holds an attribution.
    /// `None` means no entry: the function holds no direct print site and is
    /// not the explicit entry (a library-linked function, for instance).
    #[must_use]
    pub fn for_function(&self, function: MirFunctionId) -> Option<&DisplayTokens> {
        let id = self.by_function.get(&function)?;
        self.tokens.get(id.0 as usize)
    }
}

#[cfg(test)]
#[path = "display_tokens_test.rs"]
mod tests;
