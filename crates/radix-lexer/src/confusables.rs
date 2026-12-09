//! UTS #39 confusable-skeleton computation for identifier security checks.
//!
//! Implements the normative UTS #39 Section 4 `skeleton(X)` transform over the
//! complete Unicode 16.0.0 `confusables.txt` (`MA`) mapping table in
//! [`super::confusables_table`]:
//! 1. Convert input to NFD.
//! 2. Replace each scalar that appears in the `MA` table with its prototype string.
//! 3. Reapply NFD to the mapped sequence.
//!
//! Two distinct identifiers with identical skeletons are visually confusable. This module
//! computes skeletons only; scope tracking and warning emission belong to `radix-semantic`.

use super::confusables_table::{CONFUSABLE_ENTRIES, PROTOTYPE_POOL};
use unicode_normalization::UnicodeNormalization;

/// Look up the UTS #39 `MA` confusable prototype string for `c`, if mapped.
pub(crate) fn lookup_prototype(c: char) -> Option<&'static str> {
    let key = u32::from(c);
    let idx = CONFUSABLE_ENTRIES
        .binary_search_by_key(&key, |&(source, _)| source)
        .ok()?;
    let packed = CONFUSABLE_ENTRIES[idx].1;
    let offset = (packed >> 8) as usize;
    let len = (packed & 0xFF) as usize;
    PROTOTYPE_POOL.get(offset..offset + len)
}

/// Compute the UTS #39 confusable skeleton of `text`.
///
/// Follows UTS #39 Section 4: NFD decomposition, single-pass `MA` prototype
/// substitution using the complete Unicode 16.0.0 `confusables.txt` table, and
/// final NFD normalization. Two distinct spellings with equal skeletons are
/// visually confusable. The returned string is an internal comparison key,
/// never a replacement identifier.
#[must_use]
pub fn confusable_skeleton(text: &str) -> String {
    let mut mapped = String::with_capacity(text.len());
    for ch in text.nfd() {
        if let Some(proto) = lookup_prototype(ch) {
            mapped.push_str(proto);
        } else {
            mapped.push(ch);
        }
    }
    mapped.nfd().collect()
}

#[cfg(test)]
#[path = "confusables_test.rs"]
mod confusables_test;
