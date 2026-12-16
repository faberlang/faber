//! Opt-in phase timings for the reduction fixes and their existing tensor/kernel neighbours.
//!
//! Run one existing corpus source per process, with `FABER_REDUCTION_TIMING_CASE` set to its
//! repository-relative path. This uses the production preparation, bridge, JIT, and CPU session;
//! it never rewrites Faber source or times an interpreter in place of native execution.

use super::*;
use std::time::Instant;

#[test]
#[ignore = "paired performance probe; set FABER_REDUCTION_TIMING_CASE to an executable corpus case"]
fn reduction_phase_timings() {
    let case = std::env::var("FABER_REDUCTION_TIMING_CASE").expect("corpus source path");
    let input = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(&case);
    let (config, pack) = crate::package::config_with_locale(
        radix::module::codegen::Target::MirClif,
        &input,
        None,
        None,
    )
    .expect("case configuration");
    let rendering = FailureRendering {
        mode: radix::services::DiagnosticMode::default(),
        pack,
    };
    let mut host = radix_mir_values::BufferHost::default();
    let prepare = Instant::now();
    radix::program::mir::with_interpreted_bound_package_mir(
        &config,
        &input,
        &mut host,
        &crate::package::mir::faber_mir_seams(),
        |lowered, validated, _, _| {
            let prepare_ns = prepare.elapsed().as_nanos();
            let setup = Instant::now();
            let session = if crate::package::mir::lowered_declares_kernels(lowered) {
                let admitted = crate::device_cli::mir_session::admit_device_session(
                    &input,
                    DeviceSelection::Cpu,
                    &mut crate::device_cli::mir_session::cpu_device_registry(None),
                    CpuDeviceShape::default(),
                )?;
                Some(crate::device_cli::mir_session::session_dispatcher(
                    &input, admitted, lowered, validated,
                )?)
            } else {
                None
            };
            let mut device_route = radix_mir_clif::capability::DeviceRoute::default();
            if let Some(session) = &session {
                let dispatcher = session.dispatcher.borrow();
                device_route.dispatch_targets = dispatcher.dispatch_targets().into_iter().collect();
                device_route.declined = dispatcher.declined().into_iter().collect();
            }
            let interner = validated
                .validation()
                .interner
                .as_interner()
                .expect("interner");
            let mut symbols = crate::faber_rt_clif::runtime_symbols();
            symbols.extend(bridge_symbols());
            let setup_ns = setup.elapsed().as_nanos();
            let jit = Instant::now();
            let program =
                radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &device_route)
                    .expect("native JIT emission");
            let jit_ns = jit.elapsed().as_nanos();
            if let Some(session) = &session {
                let specs =
                    build_dispatch_value_specs(validated, interner, &device_route.dispatch_targets);
                install(
                    Rc::clone(&session.dispatcher),
                    Vec::new(),
                    false,
                    input.clone(),
                    rendering.clone(),
                    None,
                    specs,
                    JitBuildPhases::default(),
                );
            } else {
                install_host_tensors(Vec::new(), input.clone(), rendering.clone());
            }
            let native = Instant::now();
            // SAFETY: the JIT image and its registered runtime symbols outlive this call.
            let status =
                unsafe { crate::faber_rt_clif::run_program(Vec::new(), program.incipit()) };
            let native_ns = native.elapsed().as_nanos();
            DEVICE_BRIDGE.with(|bridge| bridge.borrow_mut().take());
            assert_eq!(status, 0, "native case exit");
            eprintln!(
                "REDUCTION_TIMING {}",
                serde_json::json!({"case": case, "prepare_ns": prepare_ns, "setup_ns": setup_ns,
                    "jit_ns": jit_ns, "native_ns": native_ns}),
            );
            Ok(())
        },
    )
    .expect("case preparation");
}
