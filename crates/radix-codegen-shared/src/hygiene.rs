//! Compiler-inserted binding spellings and per-function temporary allocation.
//!
//! User spellings recovered by `names::NameCatalog` stay with user declarations;
//! compiler temporaries adapt around them. `TempScope` tracks caller-supplied user
//! names, fixed local spellings, and prior allocations. Its `(kind, key)` mapping
//! is stable only within that scope, and allocation order affects new names.
//!
//! The constants and standalone formatting functions do not reserve names or
//! check collisions. Their callers must arrange a safe lexical namespace and
//! unique IDs; some families intentionally share a spelling pattern. Runtime
//! helper names remain in their own namespace. No source resolution, diagnostics,
//! I/O, or global allocation state lives here.

use std::collections::{HashMap, HashSet};

/// `fac` / `cape` / `iace` success binding in `match` arms.
pub const FAC_OK: &str = "ok";

/// `fac` / `cape` / `iace` error binding in `match` arms.
pub const FAC_ERR: &str = "err";

/// `@ cursor` yield accumulator.
pub const YIELDED: &str = "y0";

/// Go lazy `fiunt` yield callback.
pub const YIELD_FN: &str = "y1";

/// `lege` stdin scratch buffer.
pub const INPUT: &str = "u0";

/// Optional-chain / map-get scratch receiver.
pub const OPTIONAL: &str = "o0";

/// Optional-chain receiver captured before the chain's operands run.
pub const OPTIONAL_RECEIVER: &str = "o0r";

/// `filter` / `map` / `fold` closure item parameter.
pub const CLOSURE_ITEM: &str = "x";

/// `fold` accumulator parameter.
pub const CLOSURE_ACC: &str = "a";

/// `split` element parameter.
pub const CLOSURE_SPLIT: &str = "q";

/// `verte` map literal key parameter.
pub const MAP_KEY: &str = "k";

/// `verte` map literal value parameter.
pub const MAP_VAL: &str = "w";

/// Go `[]rune` buffer in text slice lowering.
pub const RUNES: &str = "g0";

/// Go assembled rune output buffer.
pub const SLICE_OUT: &str = "out0";

/// Copy-with-changes base copy (`Genus { … } ex source`); override
/// temporaries append an ordinal (`b0_1`, `b0_2`, …).
pub const UPDATE_BASE: &str = "b0";

/// Generic element parameter of a Rust tensor edge-policy provider impl.
///
/// This is item-level spelling, not a local allocated or reserved by `TempScope`;
/// callers must keep the generated item namespace free for it.
pub const RUST_TENSOR_ELEMENT_PARAM: &str = "__FaberTensorElement";

/// The `PhantomData` marker field of a record whose type parameters are not
/// otherwise used by a field.
pub const RUST_STRUCT_TYPE_MARKER_FIELD: &str = "__faber_type_marker";

/// Fixed local spellings reserved by [`TempScope`], excluding item-level names.
const FIXED_NAMES: [&str; 15] = [
    FAC_OK,
    FAC_ERR,
    YIELDED,
    YIELD_FN,
    INPUT,
    OPTIONAL,
    OPTIONAL_RECEIVER,
    CLOSURE_ITEM,
    CLOSURE_ACC,
    CLOSURE_SPLIT,
    MAP_KEY,
    MAP_VAL,
    RUNES,
    SLICE_OUT,
    UPDATE_BASE,
];

/// Per-function compiler temporaries.
///
/// Names are `<letter><n>` with `n` counted per letter from `0` inside one
/// function. The counter increments across claimed candidates as well as
/// successful allocations. Only supplied user names, `FIXED_NAMES`, and prior
/// allocations are reserved: the caller must include every other live name.
/// One `(kind, key)` always returns one name within a scope; cloning a scope
/// copies its state rather than sharing future reservations.
#[derive(Debug, Clone)]
pub struct TempScope {
    taken: HashSet<String>,
    assigned: HashMap<(char, u32), String>,
    next: HashMap<char, u32>,
}

impl TempScope {
    /// Start a scope for one function. `user_names` are the names the function
    /// declares; they and the fixed hygiene names are skipped by the allocator.
    #[must_use]
    pub fn new<I, S>(user_names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut taken: HashSet<String> =
            FIXED_NAMES.iter().map(|name| (*name).to_owned()).collect();
        taken.extend(user_names.into_iter().map(|name| name.as_ref().to_owned()));
        Self {
            taken,
            assigned: HashMap::new(),
            next: HashMap::new(),
        }
    }

    /// Return the owned spelling for `(kind, key)`, allocating on first use.
    ///
    /// Choose an ASCII hygiene letter for `kind`; this is a caller convention,
    /// not validated here. `key` is caller-defined identity, not a global HIR ID.
    /// Existing mappings return the same spelling without advancing counters.
    /// New mappings reserve the next unclaimed `<kind><n>` for the whole scope.
    ///
    /// # Panics
    ///
    /// With overflow checks enabled, panics if a per-letter `u32` counter is
    /// exhausted. There is no fallible exhaustion result.
    pub fn name(&mut self, kind: char, key: u32) -> String {
        if let Some(existing) = self.assigned.get(&(kind, key)) {
            return existing.clone();
        }
        let counter = self.next.entry(kind).or_insert(0);
        let name = loop {
            let candidate = format!("{kind}{counter}");
            *counter += 1;
            if !self.taken.contains(&candidate) {
                break candidate;
            }
        };
        self.taken.insert(name.clone());
        self.assigned.insert((kind, key), name.clone());
        name
    }
}

/// Expression-or-receiver temporary (`struct`, `vec`, `list`, text base).
#[must_use]
pub fn temp(id: u32) -> String {
    format!("t{id}")
}

/// Loop item scratch when the binding name is not emitted directly.
#[must_use]
pub fn item(def_id: u32) -> String {
    format!("i{def_id}")
}

/// Range / slice start bound.
#[must_use]
pub fn range_start(scope: u32) -> String {
    format!("s{scope}")
}

/// Range / slice end bound.
#[must_use]
pub fn range_end(scope: u32) -> String {
    format!("e{scope}")
}

/// Range step (delta).
#[must_use]
pub fn range_step(scope: u32) -> String {
    format!("d{scope}")
}

/// Range terminal limit.
#[must_use]
pub fn range_limit(scope: u32) -> String {
    format!("l{scope}")
}

/// Range loop cursor.
#[must_use]
pub fn range_cursor(scope: u32) -> String {
    format!("n{scope}")
}

/// Materialized range values (`itera ab` lowering).
#[must_use]
pub fn range_values(scope: u32) -> String {
    format!("v{scope}")
}

/// Predicate closure for `filter`.
#[must_use]
pub fn filter(id: u32) -> String {
    format!("f{id}")
}

/// Mapper closure for `map`.
#[must_use]
pub fn mapper(id: u32) -> String {
    format!("m{id}")
}

/// Count operand for `take` / `skip` style list ops.
#[must_use]
pub fn count(id: u32) -> String {
    format!("c{id}")
}

/// Reducer closure for `fold`.
#[must_use]
pub fn reducer(id: u32) -> String {
    format!("h{id}")
}

/// Text method scratch argument.
#[must_use]
pub fn text_arg(id: u32) -> String {
    format!("a{id}")
}

/// Text `split` separator scratch.
#[must_use]
pub fn text_sep(id: u32) -> String {
    format!("j{id}")
}

/// Text `replace` old substring scratch.
#[must_use]
pub fn text_old(id: u32) -> String {
    format!("o{id}")
}

/// Text `replace` new substring scratch.
#[must_use]
pub fn text_new(id: u32) -> String {
    format!("p{id}")
}

/// Go single-rune index scratch.
#[must_use]
pub fn rune_index(scope: u32) -> String {
    format!("n{scope}")
}

/// `perge`-through-`fac` flag and wrapper-loop label for a caller-owned route ID.
///
/// Both use `k<route>`; the emitter must put labels and variables in separate
/// target namespaces and keep the spelling free of user-binding collisions.
#[must_use]
pub fn perge_route(route: u32) -> String {
    format!("k{route}")
}

/// Left/right operand bindings for an IEEE 754 float `minimum`/`maximum`.
#[must_use]
pub fn extremum_operands(id: u32) -> (String, String) {
    (format!("b{id}"), format!("r{id}"))
}

#[cfg(test)]
#[path = "hygiene_test.rs"]
mod tests;
