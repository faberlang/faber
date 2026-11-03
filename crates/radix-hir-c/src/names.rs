//! ASCII identifier allocation for the C emitter's binding and item scopes.
//!
//! Callers supply names already prefixed for their role: locals/parameters use the shared
//! `prefixed_binding_name` policy (`l_`/`p_`), and item emission selects its own prefixes.
//! `sanitize_ident` performs lossy character replacement; this module adds exact, case-sensitive
//! collision tracking. Claims are deterministic for a fixed reservation set and claim order:
//! hash-table iteration never chooses a spelling. It does not resolve symbols, choose linkage,
//! or check C keywords.
//!
//! Each `Namer` owns its reservation set, with no implicit parent scope. `lib.rs` and `items.rs`
//! create separate entry/function and file-scope allocators and reserve imported C symbols.
//! With valid nonreserved prefixes, claimed names remain ASCII identifiers and avoid ordinary
//! C keywords and leading-underscore reserved spellings. Foreign header/macro collisions beyond
//! that prefix policy are not verified here. Only the reservation set changes; there is no I/O
//! or diagnostic channel. Declarations and references retain the chosen strings in emitter maps.

use handroll::FxHashSet;
use radix_codegen_shared::sanitize_ident;

/// Allocate unique sanitized names within a caller-chosen C scope.
/// Reservations include both explicit `reserve` calls and successful claims. A fresh/default
/// allocator is empty; cloning copies its reservations but does not share later claims.
/// Prefix validity is the caller's responsibility, not something this set enforces. Names cannot
/// be released or retroactively renamed: declaration and reference tables must keep each returned
/// spelling for the lifetime of the generated scope.
#[derive(Clone, Default)]
pub(crate) struct Namer {
    /// Sanitized spellings already unavailable for claims, including imported symbols.
    taken: FxHashSet<String>,
}

impl Namer {
    /// Create an empty allocator, used for entry bodies, functions, and file-scope items.
    /// No runtime names, C keywords, or parent-scope names are reserved automatically.
    pub(crate) fn program_scope() -> Self {
        Self::default()
    }

    /// Reserve a spelling without choosing an alternative or returning a name.
    /// Sanitizes with `l_` as the empty-input fallback; repeated reservations are harmless.
    /// Item collection uses this before claiming private names so they cannot collide with
    /// an imported function's C symbol. That symbol must already be a valid C identifier, since
    /// calls use it verbatim but this set stores its sanitized spelling. Reserving after a claim
    /// does not rename that claim or report a conflict.
    pub(crate) fn reserve(&mut self, name: &str) {
        self.taken.insert(sanitize_ident(name, "l_"));
    }

    /// Sanitize a prefixed name, reserve it, and return an owned spelling unused by this allocator.
    /// Each non-ASCII/invalid Unicode scalar becomes one underscore, not one per UTF-8 byte;
    /// empty input falls back to `l_`, and a leading ASCII digit gains an underscore. On collision,
    /// tries `_1`, `_2`, and so on, checking full spellings including earlier suffixes. Distinct
    /// Unicode names can therefore collide, while `l_x` and `l_X` remain distinct. This does not
    /// add a role prefix or escape keywords: callers must supply a safe prefix.
    ///
    /// # Panics
    /// Exhausting the `u32` suffix counter can panic with overflow checks enabled; there is no
    /// structured exhaustion error.
    pub(crate) fn claim(&mut self, prefixed: &str) -> String {
        let base = sanitize_ident(prefixed, "l_");
        let mut candidate = base.clone();
        let mut suffix = 1_u32;
        // Check complete candidates, not a per-base count: a prior source name may already
        // occupy a suffix such as `l_x_1`, even if it was not allocated as a collision fallback.
        while self.taken.contains(&candidate) {
            candidate = format!("{base}_{suffix}");
            suffix += 1;
        }
        self.taken.insert(candidate.clone());
        candidate
    }
}
