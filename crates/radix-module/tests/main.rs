//! The radix-module integration tests, built as one test binary.
//!
//! Each file beside this one is a module of the `integration` test target
//! (`autotests = false` in Cargo.toml), so the crate is linked once for all of
//! them and their tests run in parallel. Hygiene is not a module here: each
//! crate's `hygiene.toml` is enforced by the workspace-wide test in
//! `radix-hygiene`. Feature and platform gates stay on each module as its own
//! `#![cfg(...)]`.

mod backend_presentation_guard;
mod backward_emit_test;
mod backward_skip_test;
#[cfg(feature = "mir-clif")]
mod bounded_trap_text_test;
mod console_additional_migration_test;
mod console_grouped_migration_test;
mod console_migration_test;
mod conversio_assign_backend_test;
mod convert_test;
mod deprecated_io_test;
mod faber_render_trivia;
mod fhir_explicit_size_roundtrip;
mod fhir_locale_roundtrip;
mod fhir_malformed;
mod for_until_guard_test;
mod frontmatter_signature_test;
mod hir_artifact_adversarial;
mod hir_artifact_round_trip;
mod hir_trivia;
mod k8_filum_cross_row_test;
mod legacy_output_input_test;
mod locale002_explicit_pack;
mod math_word_locale002;
mod matrix_tensor_trap_test;

#[cfg(feature = "hir-fhir")]
mod artifact_expr_facts_test;
#[cfg(feature = "hir-fhir")]
mod format2_hir_test;
#[cfg(feature = "hir-fhir")]
mod portable_hir_compact_test;
mod readme_examples_test;
mod release_skill_examples_test;
#[cfg(feature = "mir-clif")]
mod source_math_refusal;
#[cfg(all(feature = "mir-clif", feature = "hir-fhir"))]
mod stored_failable_async_replay_jit_test;
mod types_test;
#[cfg(feature = "mir-clif")]
mod wide_signed_promotion_test;

mod intersection_map_test;

#[cfg(feature = "mir-clif")]
mod apud_admission_clif_test;
#[cfg(feature = "mir-clif")]
mod targeted_control_clif_test;
#[cfg(all(feature = "mir-clif", feature = "hir-faber"))]
mod targeted_control_surface_test;
mod value_ascii_clif_test;

mod family_record_variant_clif_test;
mod optional_nested_shared_clif_test;

#[cfg(feature = "hir-faber")]
mod common_style_test;
#[cfg(feature = "hir-faber")]
mod format_norma_invariants_test;
#[cfg(feature = "hir-faber")]
mod open_and_direct_call_test;
#[cfg(feature = "hir-faber")]
mod preserve_surface;
#[cfg(feature = "hir-faber")]
mod tacet_literal_roundtrip_test;
