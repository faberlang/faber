//! The faber integration tests, built as one test binary.
//!
//! Most files beside this one are modules of the single `integration` test
//! target (`autotests = false` in Cargo.toml), so the compiler is linked once
//! for all of them rather than once per file. Hygiene runs as a separate test
//! target for CI's crate-level hygiene check. Feature gates stay on each
//! module as its own `#![cfg(...)]`.

mod c_build_cli_test;
mod check_annotation_stage_lints_test;
mod check_device_advice_test;
#[cfg(feature = "mir-clif")]
mod clif_carrier_chain_pipeline_test;
mod clif_jit_parity_regression_test;
mod clif_jit_test;
mod clif_tensor_views_test;
#[cfg(all(feature = "run", feature = "device-runtime"))]
mod cluster_env_bootstrap_test;
#[cfg(all(feature = "run", feature = "device-runtime"))]
mod cluster_gpu_cli_test;
#[cfg(all(feature = "run", feature = "device-runtime"))]
mod cluster_verification_test;
mod cmd_hir_load_test;
mod compile_time_local_run_test;
mod complex_endian_io_corpus_test;
mod complexity_budget_test;
mod corpus_behavior_stdout_regression;
mod corpus_product_applied_size_test;
mod corpus_sexp_traps_test;
mod cpu_admission_forms_test;
mod cpu_lane_kir_test;
mod cpu_lane_stripe_test;
mod cpu_param_order_test;
mod cpu_runtime_reduction_kir_test;
mod cross_module_float_generic_test;
mod cross_module_policy_generic_test;
mod debug_cli_test;
mod device_buffer_reuse;
mod device_kernels_debug_test;
mod distributed_sum_kir_test;
mod doc_norma_cli_test;
mod dynamic_gather_device_test;
mod embedded_skill_examples_test;
mod emit_fhir_integration_test;
mod emit_fhir_without_feature_test;
mod emit_integration_test;
mod emit_kir_integration_test;
mod emit_ptx_text_test;
mod emitter_cuda_cli_test;
mod emitter_plugin_integration_test;
mod emitter_route_integration_test;
mod exit_status_test;
mod fhir_integration_test;
#[cfg(feature = "hir-faber")]
mod format_integration_test;
mod format_kernel_modules;
mod hir_inspect_test;
mod host_copy_into_device_route_test;
#[cfg(feature = "run")]
mod init_cold_start_test;
#[cfg(feature = "device")]
mod kernel_clusters;
mod kernel_complexity_test;
mod kernel_head_equivalence_test;
#[cfg(feature = "hir-faber")]
mod kernel_tier_test;
mod kir_integer_envelope_test;
mod library_home_dispatch_test;
mod locale_lanes_test;
mod macos_clif_build_test;
mod manifest_check_test;
mod metal_a2_flood_kir_test;
mod metal_lane_gaps_kir_test;
mod metal_tensor_kernel_kir_test;
mod norma_examples_check_test;
mod norma_integration_check_test;
mod norma_module_check_test;
mod portable_hir_cli_test;
mod public_cut_target_gate_test;
mod record_gradient_ad_test;
mod reduction_jit_test;
mod ref_param_struct_literal_test;
mod route_signed_width_test;
#[cfg(feature = "interpreter")]
mod run_default_engine_test;
mod run_host_tensor_jit_test;
#[cfg(feature = "interpreter")]
mod run_integration_test;
mod run_target_test;
#[cfg(feature = "hir-ts")]
mod run_ts_cli_test;
mod runtime_rowops_rank3_source;
mod runtime_rowops_source;
mod runtime_size_witness_test;
mod rust_self_output_lane_test;
mod shell_cli_test;
mod sigpipe_test;
mod target_gate_message_test;
mod tensor_lift_jit_test;
#[cfg(all(feature = "run", feature = "mir-clif"))]
mod test_jobs_cli_test;
#[cfg(feature = "interpreter")]
mod trap_text_parity_test;
mod verify_library_cli_test;

#[cfg(feature = "mir-clif")]
mod wide_index_pipeline;
mod wide_shift_corpus_test;

#[cfg(feature = "mir-clif")]
mod joined_range_jit_test;
