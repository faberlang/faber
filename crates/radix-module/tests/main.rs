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
#[cfg(feature = "hir-ts")]
mod bare_block_ts_test;
#[cfg(feature = "hir-ts")]
mod bits_list_conversion_test;
#[cfg(feature = "hir-ts")]
mod bounded_copy_test;
mod bounded_ref_carrier_test;
#[cfg(any(
    feature = "hir-ts",
    feature = "hir-python",
    feature = "hir-swift",
    feature = "mir-sexp",
    feature = "mir-clif"
))]
mod bounded_trap_text_test;
#[cfg(any(
    feature = "hir-c",
    feature = "hir-python",
    feature = "hir-rust",
    feature = "mir-sexp"
))]
mod byte_vector_trap_test;
mod c_binder_conversion_test;
mod c_discard_binding_test;
#[cfg(feature = "hir-rust")]
mod channel_half_stream_test;
#[cfg(feature = "hir-ts")]
mod channel_integer_test;
mod console_additional_migration_test;
mod console_grouped_migration_test;
mod console_migration_test;
mod conversio_assign_backend_test;
mod convert_test;
#[cfg(any(feature = "hir-go", feature = "hir-python", feature = "hir-ts"))]
mod decimal_power_trap_test;
mod deprecated_io_test;
mod faber_render_trivia;
mod fhir_explicit_size_roundtrip;
mod fhir_locale_roundtrip;
mod fhir_malformed;
mod for_until_guard_test;
#[cfg(feature = "hir-go")]
mod go_import_reference_test;
#[cfg(feature = "hir-go")]
mod go_lockstep_pipeline_test;
mod hir_artifact_adversarial;
mod hir_artifact_round_trip;
mod hir_trivia;
#[cfg(feature = "mir-wasm")]
mod inf_conversion_trap_test;
mod k8_filum_cross_row_test;
mod legacy_output_input_test;
mod locale002_explicit_pack;
mod math_word_locale002;
mod matrix_tensor_trap_test;

#[cfg(feature = "hir-ts")]
mod numeric_list_conversion_test;
mod pipeline_smoke_test;
mod reduction_swift_nan_test;
mod release_skill_examples_test;
#[cfg(feature = "mir-clif")]
mod source_math_refusal;
mod swift_bounded_bits_test;
#[cfg(any(
    feature = "hir-python",
    feature = "hir-swift",
    feature = "hir-rust",
    feature = "hir-ts",
    feature = "mir-sexp"
))]
mod text_window_trap_test;
mod types_test;
#[cfg(feature = "mir-clif")]
mod wide_signed_promotion_test;

mod loop_binder_rebind_emit_test;
mod mask_equality_emit_test;

mod intersection_map_test;

mod value_ascii_clif_test;

mod family_record_variant_clif_test;
mod optional_nested_shared_clif_test;
