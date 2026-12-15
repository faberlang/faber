//! prior work: an optional value (`T ∪ nihil`) stored into a declared cell
//! that cannot hold `nihil` is `SEM010 optional_into_plain_cell`, not a silent
//! unwrap. Narrowing, `vel` and an optional destination stay accepted.
//!
//! Fixtures use the latin spellings (the unit-test harness has no en pack).

// prior work: the same named error at argument, return, field-init, throw,
// yield, element and element-assignment stores.

// A `sponte` parameter or field is an optional target: an optional value
// stored into it is an optional-into-optional store, not an unwrap.

// prior work: only a `sponte` parameter is an optional target. A parameter
// that merely has a default is omittable but still a plain slot, so an optional
// argument into it is `SEM010`.
