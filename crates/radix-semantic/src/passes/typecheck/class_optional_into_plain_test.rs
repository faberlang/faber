//! prior work: inside a genus method the genus's own type parameter is as
//! rigid as a free generic function's, so a `T ∪ nihil` stored into a `T` slot
//! (a list element, a field, a return) is `SEM010 optional_into_plain_cell` in
//! both. A callee signature that mentions the genus's `T` (`lista<T>.appende`)
//! once instantiated a fresh inference variable for it, which swallowed the
//! optional silently.
//!
//! Fixtures use the latin spellings (the unit-test harness has no en pack).
