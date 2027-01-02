//! The faber integration tests, built as one test binary.
//!
//! Most files beside this one are modules of the single `integration` test
//! target (`autotests = false` in Cargo.toml), so the compiler is linked once
//! for all of them rather than once per file. Hygiene runs as a separate test
//! target for CI's crate-level hygiene check. Feature gates stay on each
//! module as its own `#![cfg(...)]`.

mod agent_hosted_parity_test;
mod agent_run_test;
mod bare_discovery_test;
mod check_annotation_stage_lints_test;
#[cfg(feature = "mir-clif")]
mod clif_alloc_probe_test;
#[cfg(feature = "mir-clif")]
mod clif_async_timer_pipeline_test;
#[cfg(feature = "mir-clif")]
mod clif_byte_list_probe_test;
#[cfg(feature = "mir-clif")]
mod clif_carrier_chain_pipeline_test;
#[cfg(feature = "mir-clif")]
mod clif_ir_cache_test;
mod clif_jit_parity_regression_test;
mod clif_jit_test;
#[cfg(feature = "mir-clif")]
mod clif_list_buffer_recycle_test;
#[cfg(feature = "mir-clif")]
mod clif_list_growth_alias_test;
#[cfg(feature = "mir-clif")]
mod clif_packed_byte_list_test;
#[cfg(feature = "mir-clif")]
mod clif_pair_scalar_lowering_test;
#[cfg(feature = "mir-clif")]
mod clif_record_presize_test;
#[cfg(feature = "mir-clif")]
mod clif_scoped_arena_test;
mod clif_tensor_views_test;
mod cmd_hir_load_test;
mod compile_time_local_run_test;
mod complex_endian_io_corpus_test;
mod complexity_budget_test;
mod corpus_behavior_stdout_regression;
mod corpus_product_applied_size_test;
mod corpus_sexp_traps_test;
mod cross_module_float_generic_test;
mod cross_module_policy_generic_test;
mod db2_scopes_test;
mod debug_cli_test;
mod device_plugin_dispatch_test;
mod doc_norma_cli_test;
mod embedded_norma_test;
mod embedded_skill_examples_test;
mod emit_fhir_integration_test;
mod emit_fhir_without_feature_test;
mod emit_integration_test;
mod emit_kir_integration_test;
mod emitter_cuda_cli_test;
mod emitter_plugin_integration_test;
mod emitter_route_integration_test;
#[cfg(unix)]
mod emitter_test_emission_test;
mod exit_status_test;
mod explicit_argv_test;
mod external_inf_preflight_test;
mod fhir_integration_test;
#[cfg(feature = "hir-fhir")]
mod format2_hir_cli_test;
#[cfg(feature = "hir-faber")]
mod format_integration_test;
mod format_kernel_modules;
mod go_run_test;
mod hir_inspect_test;
#[cfg(feature = "run")]
mod init_cold_start_test;
mod ir_cache_bypass_test;
mod ir_cache_check_test;
mod ir_cache_comptime_reads_test;
mod ir_cache_exact_hit_test;
mod ir_cache_frontend_skip_test;
mod ir_cache_lazy_reload_test;
mod ir_cache_maintenance_test;
mod ir_cache_run_and_test;
mod ir_cache_template_deps_test;
mod ir_cache_transport_reuse_test;
mod ir_export_cli_test;
mod kernel_complexity_test;
mod kernel_head_equivalence_test;
#[cfg(feature = "hir-faber")]
mod kernel_tier_test;
mod lean_hir_air_cache_test;
mod library_home_dispatch_test;
mod lir_canonical_cache_test;
mod locale_lanes_test;
mod macos_clif_build_test;
mod manifest_check_test;
mod norma_examples_check_test;
mod norma_integration_check_test;
mod norma_module_check_test;
mod package_lir_test;
#[cfg(all(unix, feature = "hir-fhir", feature = "run"))]
mod pass_cache;
#[cfg(all(unix, feature = "hir-fhir", feature = "run"))]
mod pass_emit;
#[cfg(all(feature = "hir-fhir", feature = "run"))]
mod pass_emit_package;
#[cfg(all(feature = "hir-fhir", feature = "run"))]
mod pass_order;
#[cfg(all(unix, feature = "hir-fhir", feature = "run"))]
mod pass_synthesis;
#[cfg(all(feature = "hir-fhir", feature = "run"))]
mod pass_wire_identity;
mod phase_counts_test;
mod portable_air_cli_test;
mod portable_hir_cli_test;
mod portable_lir_cli_test;
mod prefer_membership_test;
mod public_cut_target_gate_test;
mod racket_external_test;
mod reduction_jit_test;
mod ref_param_struct_literal_test;
mod route_collection_opener_test;
mod route_signed_width_test;
mod run_host_tensor_jit_test;
mod run_target_test;
mod runtime_size_witness_test;
mod shell_cli_test;
mod signed_input_cli_test;
mod sigpipe_test;
mod space_opt_float_source_test;
mod space_opt_inspect_test;
#[cfg(feature = "mir-clif")]
mod space_reduction_test;
mod target_gate_message_test;
mod tensor_lift_jit_test;
#[cfg(all(feature = "run", feature = "mir-clif"))]
mod test_jobs_cli_test;
mod typescript_package_plugin_test;
mod unified_kernel_order_test;
mod verify_library_cli_test;
mod wide_integer_lir_cli_test;

#[cfg(feature = "mir-clif")]
mod wide_index_pipeline;
mod wide_shift_corpus_test;

#[cfg(feature = "mir-clif")]
mod joined_range_jit_test;
#[cfg(all(feature = "run", feature = "mir-clif"))]
mod scoped_library_imports_test;

#[cfg(all(unix, feature = "device"))]
mod stablehlo_external_test;
mod standalone_air_ir_cache_cli_test;
