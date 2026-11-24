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
        radix::module::codegen::Target::MirFmirBinary,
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
                let admitted = crate::package::mir::admit_device_session(
                    &input,
                    DeviceSelection::Cpu,
                    &mut crate::package::mir::cpu_device_registry(None),
                    CpuDeviceShape::default(),
                )?;
                Some(crate::package::mir::session_dispatcher(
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
            let mut symbols = faber_rt_clif::runtime_symbols();
            symbols.extend(bridge_symbols());
            let setup_ns = setup.elapsed().as_nanos();
            let jit = Instant::now();
            let program =
                radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &device_route)
                    .expect("native JIT emission");
            let jit_ns = jit.elapsed().as_nanos();
            if let Some(session) = &session {
                let (record_layouts, record_cells) = record_tensor_specs(validated, interner);
                let specs = DispatchValueSpecs {
                    genus: genus_cell_specs(validated, &device_route.dispatch_targets),
                    vectors: vector_param_specs(validated, &device_route.dispatch_targets),
                    record_layouts,
                    record_cells,
                };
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
            let status = unsafe { faber_rt_clif::run_program(Vec::new(), program.incipit()) };
            let native_ns = native.elapsed().as_nanos();
            BRIDGE.with(|bridge| bridge.borrow_mut().take());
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

/// Exercise the previously supported floating lift operators without front-end/JIT or console
/// costs hiding a per-cell dispatch regression. Fresh bridge registries keep reclamation out of
/// the measurement; each sample is one operation over the same dense input.
#[test]
#[ignore = "paired host tensor throughput probe"]
fn floating_lift_throughput() {
    // SAFETY: the test entry has the runtime's arena-taking C ABI and returns normally.
    assert_eq!(
        unsafe { faber_rt_clif::run_program(Vec::new(), measure_floating_lifts) },
        0
    );
}

unsafe extern "C" fn measure_floating_lifts(arena: *const std::ffi::c_void) -> i32 {
    const COUNT: usize = 65_536;
    // SAFETY: run_program keeps its arena live throughout this callback.
    let arena = unsafe { &*arena.cast::<Arena>() };
    for op in [0, 1, 2, 3] {
        let mut samples = Vec::new();
        for sample in 0..12 {
            install_host_tensors(
                Vec::new(),
                PathBuf::from("floating-lift-throughput"),
                FailureRendering {
                    mode: radix::services::DiagnosticMode::default(),
                    pack: None,
                },
            );
            let value = tensor_value_filled(
                Value::Float(6.0),
                Some(DenseKind::F64),
                COUNT,
                vec![i64::try_from(COUNT).expect("extent")],
                Span::default(),
            )
            .expect("source tensor");
            let Value::Tensor(tensor) = value else {
                panic!("tensor carrier");
            };
            let handle = with_bridge(arena, |state| tensor_handle(state, &tensor));
            let start = Instant::now();
            // SAFETY: the arena and input tensor stay live for this operation.
            let result = unsafe {
                tensor_lift(
                    arena,
                    op,
                    i32::try_from(abi::TAG_TENSOR).expect("tensor tag"),
                    handle,
                    i32::try_from(abi::TAG_FLOAT).expect("float tag"),
                    i64::from_ne_bytes(3.0_f64.to_bits().to_ne_bytes()),
                    abi::device::DENSE_KIND_F64,
                )
            };
            let elapsed = start.elapsed().as_nanos();
            with_bridge(arena, |state| {
                let result = lookup_tensor(arena, state, result);
                let result = result.borrow();
                let expected = [9.0, 3.0, 18.0, 2.0][usize::try_from(op).expect("operator")];
                assert_eq!(result.value_at(COUNT - 1), Some(Value::Float(expected)));
            });
            BRIDGE.with(|bridge| bridge.borrow_mut().take());
            if sample > 1 {
                samples.push(elapsed);
            }
        }
        samples.sort_unstable();
        eprintln!(
            "LIFT_TIMING {}",
            serde_json::json!({"op": op, "cells": COUNT, "median_ns": samples[samples.len() / 2]}),
        );
    }
    0
}
