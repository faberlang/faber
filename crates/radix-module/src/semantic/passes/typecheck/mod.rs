//! Driver-backed typecheck integration-test registry.
//!
//! Production typechecking is private to `radix-semantic`; this module only
//! assembles tests that need module analysis or target emission. The suites
//! exercise numeric/storage policies, bounded containers, locale-sensitive
//! intrinsics, and inferred types through the real driver rather than a second
//! typechecker. `test_support` distinguishes analysis-only acceptance from full
//! compile acceptance and matches structured diagnostic issues. Test failures
//! are assertions; registering these modules has no production side effects.
//! Analysis assertions establish front-end acceptance only. Compile assertions
//! additionally require output from the selected, compiled-in backend, but do
//! not invoke its host toolchain or execute the output. Feature-specific suites
//! must arrange their own gates rather than treating target identity as support.

/// Shared compile/analysis fixtures and structured diagnostic assertions.
///
/// Use analysis helpers for type-system claims that must not depend on a leaf
/// emitter's subset; use compile helpers when emitted-output acceptance matters.
#[cfg(test)]
#[path = "test_support.rs"]
pub mod test_support;

#[cfg(test)]
#[path = "intrinsic_locale_test.rs"]
mod intrinsic_locale_test;

#[cfg(test)]
#[path = "unsigned_integer_test.rs"]
mod unsigned_integer_test;

#[cfg(test)]
#[path = "scalar_numeric_width_test.rs"]
mod scalar_numeric_width_test;

#[cfg(test)]
#[path = "intervallum_test.rs"]
mod intervallum_test;

#[cfg(test)]
#[path = "membership_test.rs"]
mod membership_test;

#[cfg(test)]
#[path = "membership_glyph_test.rs"]
mod membership_glyph_test;

#[cfg(test)]
#[path = "bounded_textus_test.rs"]
mod bounded_textus_test;

#[cfg(test)]
#[path = "bounded_octeti_test.rs"]
mod bounded_octeti_test;

#[cfg(test)]
#[path = "bounded_ops_test.rs"]
mod bounded_ops_test;

#[cfg(test)]
#[path = "textus_index_warn_test.rs"]
mod textus_index_warn_test;

#[cfg(test)]
#[path = "modular_word_width_test.rs"]
mod modular_word_width_test;

#[cfg(test)]
#[path = "saturating_word_test.rs"]
mod saturating_word_test;

#[cfg(test)]
#[path = "trapping_word_test.rs"]
mod trapping_word_test;

#[cfg(test)]
#[path = "word_literal_equality_test.rs"]
mod word_literal_equality_test;

#[cfg(test)]
#[path = "policy_float_store_test.rs"]
mod policy_float_store_test;

#[cfg(test)]
#[path = "via_hint_test.rs"]
mod via_hint_test;

#[cfg(test)]
#[path = "nary_range_test.rs"]
mod nary_range_test;

#[cfg(test)]
#[path = "inf_type_test.rs"]
mod inf_type_test;

#[cfg(test)]
#[path = "ranged_list_test.rs"]
mod ranged_list_test;

#[cfg(test)]
#[path = "capacity_size_test.rs"]
mod capacity_size_test;

#[cfg(test)]
#[path = "ranged_policy_test.rs"]
mod ranged_policy_test;
