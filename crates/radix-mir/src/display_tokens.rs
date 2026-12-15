//! Function-local output vocabulary carried alongside MIR.
//!
//! `DisplayTokens` supplies the boolean, null, and tuple words for one reader locale. This module
//! owns a table deduplicated by token contents and a program-local function-to-table index, not
//! locale selection or value rendering. `radix-mir-lower` attributes direct diagnostic/formatting
//! sites and the explicit entry; package linking remaps those function IDs with
//! [`MirDisplayTokens::absorb`]. FMIR and the validation context carry the table to consumers.
//!
//! Producers must keep token IDs in range and function IDs coherent with their program. Public
//! fields allow malformed tables: merging skips invalid source indices, and lookup returns
//! `None` for absent or invalid attributions. The MIR runner chooses Latin tokens on `None`;
//! this module itself supplies no fallback. All operations are in-memory, with no diagnostics,
//! file access, or process execution.

use crate::MirFunctionId;
use handroll::FxHashMap;
use radix_runtime_contract::display_tokens::DisplayTokens;

/// Table-local index into [`MirDisplayTokens::tokens`], stored in the public `u32` payload.
///
/// Zero is the first entry, not a missing-value sentinel. IDs remain usable while entries are
/// neither removed nor reordered; [`MirDisplayTokens::absorb`] remaps them when tables merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DisplayTokensId(pub u32);

/// Owned token sets and output attribution for one MIR program.
///
/// `Default` is empty: no locale is implicitly interned or assigned. Equal token contents share
/// an entry even if they came from different locale names. Public mutation must preserve index
/// validity; these records do not validate that an attributed function exists.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MirDisplayTokens {
    /// Distinct token contents in first-interned order; empty until first use.
    /// Removing or reordering entries invalidates existing table-local IDs.
    pub tokens: Vec<DisplayTokens>,
    /// Program-local function IDs mapped to valid indices in `tokens`.
    /// Absence means no attribution is stored, not that the function cannot print.
    pub by_function: FxHashMap<MirFunctionId, DisplayTokensId>,
}

impl MirDisplayTokens {
    /// Reuse the first equal token set or append an owned clone and return its index.
    ///
    /// Equality is by contents, not locale identity. Linear search is intended for the small
    /// number of vocabularies in a program. Callers must keep indices representable as `u32`:
    /// an out-of-range index saturates to `u32::MAX` rather than reporting overflow.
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

    /// Intern `tokens` and assign them to the program-local `function` ID.
    ///
    /// Reassignment overwrites the previous attribution without removing unused token sets.
    /// The function need not already appear in a MIR program; the caller owns ID coherence.
    pub fn assign(&mut self, function: MirFunctionId, tokens: &DisplayTokens) {
        let id = self.intern(tokens);
        self.by_function.insert(function, id);
    }

    /// Merge all token sets and remap valid source function attributions into this table.
    ///
    /// `map_function` must use the destination program's function namespace. Existing destination
    /// assignments win; source entries with invalid token indices are silently skipped. All
    /// source token sets are interned, including unused ones. The source table is unchanged.
    ///
    /// The callback is invoked in hash-map iteration order, only for valid source indices. It
    /// should be side-effect-free and injective over source functions: colliding mapped IDs with
    /// different vocabularies have no specified winner when no destination entry existed.
    pub fn absorb(&mut self, other: &Self, map_function: impl Fn(MirFunctionId) -> MirFunctionId) {
        let remap = other
            .tokens
            .iter()
            .map(|tokens| self.intern(tokens))
            .collect::<Vec<_>>();
        // Remap token indices separately from function IDs: neither namespace survives merging.
        for (function, id) in &other.by_function {
            if let Some(mapped) = remap.get(id.0 as usize) {
                self.by_function
                    .entry(map_function(*function))
                    .or_insert(*mapped);
            }
        }
    }

    /// Borrow the vocabulary attributed to `function`, without choosing a fallback.
    ///
    /// `None` means either no function entry or an out-of-range token ID. It does not prove that
    /// the function has no output site. The reference borrows this table's owned token set.
    #[must_use]
    pub fn for_function(&self, function: MirFunctionId) -> Option<&DisplayTokens> {
        let id = self.by_function.get(&function)?;
        self.tokens.get(id.0 as usize)
    }
}

#[cfg(test)]
#[path = "display_tokens_test.rs"]
mod tests;
