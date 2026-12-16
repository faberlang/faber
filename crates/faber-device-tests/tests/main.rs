//! The `faber-device-tests` integration tests, built as one test binary.
//!
//! Each file beside this one is a module of the single `integration` test
//! target (`autotests = false` in Cargo.toml), so the compiler and device
//! runtimes are linked once for all of them.

mod support;

mod check_device_advice_test;
mod clif_jit_device_test;
mod cluster_env_bootstrap_test;
mod cluster_gpu_cli_test;
mod cluster_verification_test;
mod cpu_admission_forms_test;
mod cpu_lane_kir_test;
mod cpu_lane_stripe_test;
mod cpu_param_order_test;
mod cpu_runtime_reduction_kir_test;
mod device_buffer_reuse;
mod device_kernels_debug_test;
mod distributed_sum_kir_test;
mod dynamic_gather_device_test;
mod emit_ptx_text_test;
mod host_copy_into_device_route_test;
mod kernel_clusters;
mod kir_integer_envelope_test;
mod metal_a2_flood_kir_test;
mod metal_lane_gaps_kir_test;
mod metal_tensor_kernel_kir_test;
mod record_gradient_ad_test;
mod run_default_engine_test;
mod runtime_rowops_rank3_source;
mod runtime_rowops_source;
mod test_jobs_cpu_cli_test;
