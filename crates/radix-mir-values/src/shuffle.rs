//! Perturb observable map/set snapshots without changing their underlying hash containers.
//!
//! `Value::Map` and `Value::Set` use deterministic hashers. Shuffling their materialized sequences
//! helps expose accidental dependencies on an iteration order that is not promised. Collection
//! conversion and display code call `shuffle_unordered`; ordered collections do not use this path.
//!
//! One process-wide seed is installed by explicit configuration or by the first snapshot read,
//! whichever happens first; concurrent initializers race for the same `OnceLock`. Without explicit
//! configuration, the first read generates a random nonzero seed; flag value zero disables
//! permutation. This module does not read environment variables or command-line arguments: callers
//! pass any chosen flag value through `configure_shuffle_seed`. A fixed seed reproduces a
//! permutation for the same input sequence and length, not a canonical key order across different
//! hash-table layouts.
//!
//! The only shared mutation is one-time seed initialization (plus thread-local test overrides). No
//! diagnostics, files or processes are produced. Permutations preserve every element, but are not a
//! cryptographic randomization or a promise that different seeds always give different orders.

use std::sync::OnceLock;

/// `None` inside an initialized cell disables shuffling; an uninitialized cell defers seed choice.
static SEED: OnceLock<Option<u64>> = OnceLock::new();

#[cfg(test)]
thread_local! {
    /// Per-thread override: `None` inherits the process seed, `Some(None)` disables shuffling,
    /// and `Some(Some(seed))` pins that seed without changing process configuration.
    // Nested options directly encode override absence versus an explicitly disabled seed.
    static OVERRIDE: std::cell::Cell<Option<Option<u64>>> = const { std::cell::Cell::new(None) };
}

/// Maps a shuffle-seed flag value to a seed: `0` is shuffle off, any other value is that seed.
pub fn seed_from_flag(value: u64) -> Option<u64> {
    match value {
        0 => None,
        seed => Some(seed),
    }
}

/// Attempt to install the process-wide shuffle seed before the first snapshot is shuffled.
///
/// Zero disables shuffling; any other value pins the permutation. Returns `true` only if this call
/// initializes the seed. Returns `false` without changing it if another configuration call or an
/// earlier snapshot read already initialized it, even when the requested value is identical.
/// Configure before running programs: nested callers cannot reseed an existing process. This does
/// not reorder existing snapshots or guarantee the same input hash-table order across programs.
/// The configuration is shared by all runner instances and threads, not scoped to this caller.
/// There is no reset API, and a losing concurrent initializer gets `false`, not an error or panic.
#[must_use]
pub fn configure_shuffle_seed(value: u64) -> bool {
    SEED.set(seed_from_flag(value)).is_ok()
}

/// A per-process random non-zero seed from the standard library's randomly keyed hasher.
fn random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let seed = std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish();
    seed.max(1)
}

/// Reads the cached process seed, initializing it randomly only if no earlier configuration won.
/// Even an empty or singleton snapshot reaches this initializer before `permute` can return early.
fn shuffle_seed() -> Option<u64> {
    #[cfg(test)]
    if let Some(forced) = OVERRIDE.with(std::cell::Cell::get) {
        return forced;
    }
    *SEED.get_or_init(|| Some(random_seed()))
}

/// Run `body` with a thread-local seed override (`None` disables shuffling), restoring the previous
/// override on normal return. A panic from `body` propagates without restoring it.
#[cfg(test)]
pub fn with_seed<R>(seed: Option<u64>, body: impl FnOnce() -> R) -> R {
    let previous = OVERRIDE.with(|cell| cell.replace(Some(seed)));
    let result = body();
    OVERRIDE.with(|cell| cell.set(previous));
    result
}

/// splitmix64: a small, fast, well-mixed generator. Not a security or statistical-quality
/// requirement — determinism per seed is the only property that matters here.
fn splitmix64(state: u64) -> u64 {
    let x = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Permute a materialized unordered snapshot in place using the cached process seed.
///
/// Disabled shuffling leaves the input untouched; empty and singleton slices also remain unchanged,
/// but still initialize process configuration. Call at observable map/set sequence boundaries, not
/// on ordered collections. The generator resets for every call, so equal-length snapshots with
/// the same seed use the same index permutation; shuffling is not a stream whose state advances
/// across calls.
pub fn shuffle_unordered<T>(items: &mut [T]) {
    let Some(seed) = shuffle_seed() else {
        return;
    };
    permute(items, seed);
}

/// Apply a deterministic Fisher-Yates index permutation without reading process configuration.
///
/// Unlike the flag API, `seed == 0` is an ordinary seed here, not an off switch. Lengths below two
/// are unchanged. Taking the seed explicitly lets tests compare permutations without racing to
/// initialize the process-wide cell; no ordering is promised across algorithm changes.
pub fn permute<T>(items: &mut [T], seed: u64) {
    if items.len() < 2 {
        return;
    }
    // Mix in length so every snapshot starts its own deterministic draw sequence; no mutable RNG
    // state or element hashing is needed, and adjacent calls cannot perturb one another.
    let mut state = seed ^ (items.len() as u64).wrapping_mul(0x2545_F491_4F6C_DD1D);
    for i in (1..items.len()).rev() {
        state = splitmix64(state);
        // The remainder is at most `i`, so the conversion cannot fail; `i` is the identity
        // fallback.
        let j = usize::try_from(state % (i as u64 + 1)).unwrap_or(i);
        items.swap(i, j);
    }
}

#[cfg(test)]
#[path = "shuffle_test.rs"]
mod shuffle_test;
