//! The faber integration tests, built as one test binary.
//!
//! Each file beside this one is a module of the single `integration` test
//! target (`autotests = false` in Cargo.toml), so the compiler is linked once
//! for all of them rather than once per file. Feature gates stay on each
//! module as its own `#![cfg(...)]`.

mod c_build_cli_test;
mod check_device_advice_test;
mod clif_jit_parity_regression_test;
mod clif_jit_test;
mod clif_tensor_views_test;
mod cmd_hir_load_fhir_test;
mod compile_time_local_run_test;
mod complexity_budget_test;
mod corpus_cli;
mod corpus_sexp_traps_test;
mod cuda_descriptor_test;
mod debug_cli_test;
mod device_buffer_reuse;
mod device_kernels_debug_test;
mod emit_fhir_integration_test;
mod emit_fhir_without_feature_test;
mod emit_integration_test;
#[cfg(feature = "mir-wgsl")]
mod emit_wgsl_bindings_test;
mod exit_status_test;
mod fhir_integration_test;
#[cfg(feature = "hir-faber")]
mod format_integration_test;
mod format_kernel_modules;
mod hir_inspect_test;
mod host_copy_into_device_route_test;
mod hygiene;
#[cfg(feature = "device")]
mod kernel_clusters;
mod kernel_complexity_test;
mod kernel_head_equivalence_test;
#[cfg(feature = "hir-faber")]
mod kernel_tier_test;
mod library_home_dispatch_test;
mod llvm_host_failable_mut_state_test;
mod llvm_host_trap_parity_test;
mod locale_lanes_test;
mod manifest_check_test;
mod norma_examples_check_test;
mod norma_integration_check_test;
mod norma_module_check_test;
mod norma_sorted_map_test;
#[cfg(feature = "interpreter")]
mod norma_trap_message_test;
#[cfg(feature = "interpreter")]
mod norma_value_missing_key_test;
mod norma_vector_test;
mod public_cut_target_gate_test;
mod reduction_jit_test;
#[cfg(feature = "interpreter")]
mod run_default_engine_test;
mod run_host_tensor_jit_test;
#[cfg(feature = "interpreter")]
mod run_integration_test;
mod run_target_test;
mod runtime_rowops_source;
#[cfg(feature = "interpreter")]
mod runtime_size_witness_test;
mod rust_self_output_lane_test;
mod target_gate_message_test;
#[cfg(feature = "mir-wgsl")]
mod target_matrix_table_test;
mod tensor_lift_jit_test;
#[cfg(feature = "interpreter")]
mod trap_text_parity_test;
mod ts_list_search_parity_test;
