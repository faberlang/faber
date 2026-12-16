//! Fake-CUDA proof for `c4-inferentia-decode`: the acceptance package's two
//! direct GEMV layers plus an elementwise pass hold 16384 + 2048 = 18432 B of
//! weights, more than one fake GPU's `total_bytes` (18000 B, per-partition
//! budget 16200 B), so `N=1` refuses while `N=2` and `N=4` keep the first
//! layer's 16384 B weight as an owned row slab, hold the second layer's
//! 2048 B weight and every activation as replicas, and match the `N=1`
//! large-budget reference byte-for-byte.
//!
//! The elementwise `relu` stage is a tensor-expression kernel (an
//! `Elementwise` plan), and those use `First` by design (see `kir_lane.rs`):
//! it runs whole on the first partition and broadcasts its 256 B target and
//! its 16 B fault record to the others. That broadcast moves activations and
//! the record, never the weight slab, so the proof's no-weight-movement
//! invariants hold with the elementwise pass on the first partition.
//!
//! The fake CUDA driver records launches without executing them, so the
//! output bytes compared here are the output tensors' uploaded backings as
//! the spanning machinery re-assembles them (slab scatters, partial gathers
//! and first-partition broadcasts): distinct per-element patterns make that
//! comparison a transfer check, not a computed-output proof. On a real
//! device the kernel writes computed values instead, and the package's
//! integer-valued inputs make them exact in any fold order.

use super::cuda_spanned_lane_test::multi_gpu_registry;
use super::*;
use crate::package::mir::{
    CpuDeviceShape, faber_mir_seams, open_device_session, session_dispatcher,
};
use faber_device_runtime::radix_device_core::error::E_DEVICE_OUT_OF_MEMORY;
use faber_device_runtime::radix_device_core::runtime::{
    LayoutKind, SpanFallback, SpanPlacement, SpanStats, SpanSyncKind,
};
use radix_mir_values::dense::DenseStorage;
use std::path::Path;

/// One fake GPU's `total_bytes` for this proof: the derived per-partition
/// budget (`18000 / 10 * 9 = 16200`) stays under the 16384 B first weight, so
/// `N=1` refuses, while the `N=2` live set (8192 B slab share, the 2048 B
/// second weight, the activations, and the fault arena a split lane launch
/// halves down to) and the `N=4` live set fit under it.
const TOTAL_BYTES: u64 = 18_000;

fn host_f32_tensor(values: Vec<f32>, shape: Vec<i64>) -> Value {
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(DenseStorage::F32(values), shape).expect("f32 tensor"),
    )))
}

fn config() -> radix::module::driver::Config {
    radix::module::driver::Config::default().with_target(radix::module::codegen::Target::MirClif)
}

/// The package's weight and input fills, replicated from
/// `corpus/device/c4-inferentia-decode/src/main.fab` so the harness inputs
/// are the package's by construction. The values are integer-valued f32
/// patterns, so on a real device every partial sum is an exact integer below
/// 2^24 and the results are exact in any fold order.
fn wq_values() -> Vec<f32> {
    let mut w = Vec::with_capacity(64 * 64);
    for r in 0..64i32 {
        for c in 0..64i32 {
            w.push(((r * 7 + c * 3) % 11 - 5) as f32);
        }
    }
    w
}

fn wo_values() -> Vec<f32> {
    let mut w = Vec::with_capacity(8 * 64);
    for r in 0..8i32 {
        for c in 0..64i32 {
            w.push(((r * 5 + c * 2) % 13 - 6) as f32);
        }
    }
    w
}

fn x_values() -> Vec<f32> {
    (0..64i32).map(|c| (c % 7 - 3) as f32).collect()
}

/// Distinct per-element patterns for the activations, so the output bytes the
/// fake driver reports are recognizable after the spanning machinery's
/// transfers: any mis-ranged scatter or gather corrupts them.
fn pattern(len: usize, base: f32) -> Vec<f32> {
    (0..len).map(|index| base + index as f32).collect()
}

fn f32_output_bytes(value: &Value) -> Vec<[u8; 4]> {
    let Value::Tensor(out) = value else {
        panic!("expected output tensor");
    };
    // The logical read is the host observation that downloads the device's
    // written ranges through the tensor's residency marker.
    out.borrow()
        .logical_values()
        .expect("output tensor reads back its device values")
        .into_iter()
        .map(|v| match v {
            Value::Float(f) => (f as f32).to_le_bytes(),
            other => panic!("expected f32 float value, got {other:?}"),
        })
        .collect()
}

/// One snapshot per kernel call: the bytes pushed to the device so far and the
/// 16384 B weight's placement row as it stood after the call.
#[derive(Debug)]
struct CallSnapshot {
    host_to_device_bytes: u64,
    wq_row: Option<SpanPlacement>,
}

#[derive(Debug)]
struct InferentiaRun {
    output_bytes: Vec<[u8; 4]>,
    kir_stage_launches: u64,
    old_path_empty: bool,
    span: Option<SpanStats>,
    calls: Vec<CallSnapshot>,
    /// KIR entry names (`kir_k<function id>`) of the two GEMV stages and the
    /// relu stage, for the per-entry span assertions.
    gemv_entries: [String; 2],
    relu_entry: String,
}

#[derive(Debug)]
#[allow(dead_code)]
enum InferentiaError {
    Package(Vec<radix::module::diagnostics::Diagnostic>),
    Dispatch { call: usize, error: RunnerError },
}

fn try_run_inferentia(partitions: u32, total_bytes: u64) -> Result<InferentiaRun, InferentiaError> {
    let package =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/c4-inferentia-decode");
    let mut host = radix_mir_values::BufferHost::with_argumenta(Vec::new());
    let mut registry = multi_gpu_registry(partitions, total_bytes);
    let wq = host_f32_tensor(wq_values(), vec![64, 64]);
    let wo = host_f32_tensor(wo_values(), vec![8, 64]);
    let x = host_f32_tensor(x_values(), vec![64]);
    let q = host_f32_tensor(pattern(64, 1000.0), vec![64]);
    let h = host_f32_tensor(pattern(64, 2000.0), vec![64]);
    let y = host_f32_tensor(pattern(8, 3000.0), vec![8]);
    let mut calls: Vec<CallSnapshot> = Vec::new();
    let mut result = None;
    let mut dispatch_err = None;
    let outcome = radix::program::mir::with_interpreted_bound_package_mir(
        &config(),
        &package,
        &mut host,
        &faber_mir_seams(),
        |lowered, validated, _, _| {
            let admitted = open_device_session(
                &package,
                radix::program::mir::DeviceSelection::Cuda,
                &mut registry,
                CpuDeviceShape {
                    workers: None,
                    partitions: std::num::NonZeroU32::new(partitions).expect("nonzero"),
                },
            )?;
            let built = session_dispatcher(&package, admitted, lowered, validated)?;
            let dispatcher = built.dispatcher;
            {
                let dispatcher = dispatcher.borrow();
                assert!(dispatcher.refused.is_empty(), "{:?}", dispatcher.refused);
                assert!(!dispatcher.kir.is_empty(), "KIR printed the kernels");
                assert!(
                    dispatcher.module.is_none(),
                    "no old emitter module: every kernel launches through KIR"
                );
            }
            // Resolve the package's three kernel entries: `project` is
            // instantiated at 64x64 (wq) and 8x64 (wo) under one source name,
            // so the weight resource's flattened element count (4096 vs 512)
            // tells the two apart; `relu` is the remaining entry.
            let entries: Vec<(MirFunctionId, String, Vec<u64>)> = {
                let dispatcher = dispatcher.borrow();
                dispatcher
                    .kernels
                    .iter()
                    .map(|(id, bindings)| {
                        let name = lowered
                            .validated
                            .program()
                            .functions
                            .iter()
                            .find(|function| function.id == *id)
                            .map(|function| {
                                radix_mir::kernel_entry_name(function, &lowered.interner)
                            })
                            .unwrap_or_else(|| format!("kernel{}", id.0));
                        let elements: Vec<u64> = bindings
                            .iter()
                            .flat_map(|binding| binding.unit.resources.iter())
                            .map(|resource| resource.version.element_count)
                            .collect();
                        (*id, name, elements)
                    })
                    .collect()
            };
            assert_eq!(
                entries.len(),
                3,
                "the package lowers three kernel entries: {entries:?}"
            );
            let entry = |name: &str, weight_elements: u64| -> MirFunctionId {
                entries
                    .iter()
                    .find(|(_, entry_name, elements)| {
                        entry_name == name && elements.contains(&weight_elements)
                    })
                    .map(|(id, _, _)| *id)
                    .unwrap_or_else(|| {
                        panic!(
                            "no {name} kernel with weight {weight_elements} elements in {entries:?}"
                        )
                    })
            };
            // The package's three kernel calls: project(wq, x, q), relu(q, h),
            // project(wo, h, y). Each arg list shares the same host backing as
            // its neighbours, so the activations stay one tensor per name.
            let project_wq = entry("project", 4096);
            let relu = entry("relu", 64);
            let project_wo = entry("project", 512);
            let call_specs: [(MirFunctionId, Vec<Value>); 3] = [
                (project_wq, vec![wq.clone(), x.clone(), q.clone()]),
                (relu, vec![q.clone(), h.clone()]),
                (project_wo, vec![wo.clone(), h.clone(), y.clone()]),
            ];
            for (call, (function, args)) in call_specs.into_iter().enumerate() {
                let mut args = args;
                let hook: ResidencyHook = dispatcher.clone();
                if let Err(error) = hook
                    .borrow_mut()
                    .dispatch(function, &mut args, Span::default())
                {
                    dispatch_err = Some((call, error));
                    return Ok(());
                }
                let receipt = dispatcher.borrow().receipt();
                calls.push(CallSnapshot {
                    host_to_device_bytes: receipt.runtime.host_to_device_bytes,
                    wq_row: receipt.runtime.span.as_ref().and_then(|span| {
                        span.placement
                            .iter()
                            .find(|row| row.bytes == 16_384)
                            .cloned()
                    }),
                });
            }
            let entry_name = |id: MirFunctionId| format!("kir_k{}", id.0);
            let names = (
                entry_name(project_wq),
                entry_name(relu),
                entry_name(project_wo),
            );
            let receipt = dispatcher.borrow().receipt();
            result = Some((
                receipt.kir_stage_launches,
                receipt.old_path.is_empty(),
                receipt.runtime.span,
                names,
            ));
            Ok(())
        },
    );
    if let Err(err) = outcome {
        return Err(InferentiaError::Package(err));
    }
    if let Some((call, error)) = dispatch_err {
        return Err(InferentiaError::Dispatch { call, error });
    }
    let (kir_stage_launches, old_path_empty, span, (wq_entry, relu_entry, wo_entry)) =
        result.expect("receipt captured");
    Ok(InferentiaRun {
        output_bytes: f32_output_bytes(&y),
        kir_stage_launches,
        old_path_empty,
        span,
        calls,
        gemv_entries: [wq_entry, wo_entry],
        relu_entry,
    })
}

/// Fake-CUDA proof for `c4-inferentia-decode`:
/// - `N=1` under `total_bytes = 18000` refuses at the first GEMV because the
///   16384 B weight exceeds the 16200 B single-partition budget, identified by
///   `E_DEVICE_OUT_OF_MEMORY` with its `requested_bytes`/`budget_bytes` args.
/// - `N=2` and `N=4` under `total_bytes = 18000` succeed: the 18432 B of
///   weights exceed one fake GPU, the 16384 B weight holds as an equal-share
///   axis-0 `Slab`, the 2048 B weight and the activations hold as `Replica`,
///   the two split GEMV launches all-gather `q`/`y` partials while the relu
///   stage runs whole on the first partition and broadcasts its target and
///   fault record, the weight's bytes reach the device exactly once and keep
///   their placement row across the later calls, and the output matches the
///   `N=1` large-budget reference byte-for-byte.
#[test]
fn spanned_inferentia_decode_matches_one_partition_reference_at_two_and_four_partitions() {
    let _emitter = crate::package::device_kernels_cuda::replay::enter();
    // Check capacity against the actual harness inputs, not only the fixture's
    // documented sizes. The second weight is replicated on every partition.
    let wq_bytes = (wq_values().len() * size_of::<f32>()) as u64;
    let wo_bytes = (wo_values().len() * size_of::<f32>()) as u64;
    let budget = TOTAL_BYTES / 10 * 9;
    assert_eq!((wq_bytes, wo_bytes), (16_384, 2_048));
    assert!(wq_bytes + wo_bytes > TOTAL_BYTES);
    assert!(wq_bytes > budget);
    for partitions in [2u64, 4] {
        assert_eq!(wq_bytes % partitions, 0);
        assert!(wq_bytes / partitions + wo_bytes < budget);
    }

    // Reference on N=1 with a generous budget (1 MiB): every buffer fits as a
    // replica and the output pattern survives the round trip unchanged.
    let reference = try_run_inferentia(1, 1 << 20).expect("N=1 large-budget reference succeeds");
    assert!(reference.kir_stage_launches > 0);
    assert!(reference.old_path_empty);
    assert_eq!(
        reference.output_bytes,
        pattern(8, 3000.0)
            .into_iter()
            .map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        "N=1 reference reports the output backing's uploaded pattern"
    );

    // Weights are 16384 + 2048 = 18432 B. With total_bytes = 18000 B the
    // derived per-partition budget is 16200 B: the 16384 B wq alone exceeds it
    // (N=1 refuses), while N=2 (wq slab share 8192 B plus the 2048 B replica,
    // the activations, and the fault arena) and N=4 (share 4096 B) fit under
    // it.
    let single_tight = try_run_inferentia(1, TOTAL_BYTES);
    let error = match single_tight {
        Err(InferentiaError::Dispatch { call: 0, error }) => error,
        other => panic!(
            "N=1 under the tight {TOTAL_BYTES} B budget must refuse at the first GEMV: got {other:?}"
        ),
    };
    assert_eq!(
        error.code,
        radix_mir_values::RUNNER_CODE_INTERNAL,
        "{error:?}"
    );
    assert_eq!(error.issue, E_DEVICE_OUT_OF_MEMORY, "{error:?}");
    assert_eq!(error.arg("requested_bytes"), Some("16384"), "{error:?}");
    assert_eq!(error.arg("budget_bytes"), Some("16200"), "{error:?}");

    for partitions in [2u32, 4u32] {
        let run = try_run_inferentia(partitions, TOTAL_BYTES)
            .unwrap_or_else(|err| panic!("partitions={partitions} failed: {err:?}"));
        assert!(
            run.kir_stage_launches > 0,
            "partitions={partitions}: expected KIR launches"
        );
        assert!(
            run.old_path_empty,
            "partitions={partitions}: expected no old-path launches"
        );
        assert_eq!(
            run.calls.len(),
            3,
            "partitions={partitions}: three kernel calls dispatched"
        );

        let span = run.span.expect("spanned stats");
        assert!(
            span.split_launches > 0,
            "partitions={partitions}: expected split launches: {span:?}"
        );
        // The two GEMV stages split; the relu stage is a tensor-expression
        // kernel (an `Elementwise` plan), which uses `First` by design, so
        // it is the one first-partition launch. It broadcasts activations and
        // its fault record, never the weight slab.
        assert_eq!(
            span.first_launches, 1,
            "partitions={partitions}: expected only the relu stage on the first partition: {span:?}"
        );
        let relu = span
            .entries
            .iter()
            .find(|entry| entry.entry == run.relu_entry)
            .unwrap_or_else(|| panic!("missing relu entry: {:?}", span.entries));
        assert_eq!(relu.first_launches, 1, "{relu:?}");
        assert_eq!(relu.split_launches, 0, "{relu:?}");
        assert_eq!(relu.fallback, Some(SpanFallback::Recipe), "{relu:?}");
        for entry_name in [&run.gemv_entries[0], &run.gemv_entries[1]] {
            let entry = span
                .entries
                .iter()
                .find(|entry| &entry.entry == entry_name)
                .unwrap_or_else(|| panic!("missing entry {entry_name}: {:?}", span.entries));
            assert!(
                entry.split_launches > 0 && entry.first_launches == 0 && entry.fallback.is_none(),
                "partitions={partitions}: the GEMV stage {entry_name} must split without fallback: {entry:?}"
            );
        }

        // Placement verdicts: the 16384 B weight is an axis-0 Slab split evenly
        // across partitions; the 2048 B second weight (fitting the
        // per-partition budget) and every activation are Replicas.
        let expected_share = 16_384 / u64::from(partitions);
        let slab_rows: Vec<&SpanPlacement> = span
            .placement
            .iter()
            .filter(|row| row.bytes == 16_384)
            .collect();
        assert_eq!(
            slab_rows.len(),
            1,
            "partitions={partitions}: expected one 16384 B weight row in {:?}",
            span.placement
        );
        assert!(
            slab_rows[0].layout == LayoutKind::Slab
                && slab_rows[0].axis == Some(0)
                && slab_rows[0].shares == vec![expected_share; partitions as usize],
            "partitions={partitions}: expected equal-share axis-0 Slab for the weight: {slab_rows:?}"
        );
        assert_eq!(
            span.placement
                .iter()
                .filter(|row| row.bytes == 2048 && row.layout == LayoutKind::Replica)
                .count(),
            1,
            "partitions={partitions}: expected the 2048 B second weight to be Replica in {:?}",
            span.placement
        );
        assert_eq!(
            span.placement
                .iter()
                .filter(|row| row.bytes == 256 && row.layout == LayoutKind::Replica)
                .count(),
            3,
            "partitions={partitions}: expected x, q and h (256 B each) to be Replica in {:?}",
            span.placement
        );
        assert_eq!(
            span.placement
                .iter()
                .filter(|row| row.bytes == 32 && row.layout == LayoutKind::Replica)
                .count(),
            1,
            "partitions={partitions}: expected y (32 B) to be Replica in {:?}",
            span.placement
        );

        // No weight movement: no slab gather, relayout, stale-coherence or
        // halo exchange ever appears, and the weight's bytes are host-written
        // exactly once (one slab scatter per partition share at the first call).
        for forbidden in [
            SpanSyncKind::SlabGather,
            SpanSyncKind::Relayout,
            SpanSyncKind::StaleCoherence,
            SpanSyncKind::HaloExchange,
        ] {
            assert!(
                span.syncs.iter().all(|sync| sync.kind != forbidden),
                "partitions={partitions}: {forbidden:?} must not appear: {:?}",
                span.syncs
            );
        }
        assert_eq!(
            span.host_scatters,
            u64::from(partitions),
            "partitions={partitions}: one slab scatter per weight share, the bytes written once: {span:?}"
        );
        // The weight's placement row after the first GEMV is unchanged after
        // the later calls, and no second 16384 B upload happens after it.
        let wq_after_first = run.calls[0].wq_row.as_ref().unwrap_or_else(|| {
            panic!("partitions={partitions}: the 16384 B weight is placed after the first call")
        });
        let wq_after_last = run.calls[2]
            .wq_row
            .as_ref()
            .unwrap_or_else(|| panic!("partitions={partitions}: the weight row survives"));
        assert_eq!(
            wq_after_first, wq_after_last,
            "partitions={partitions}: the weight's placement row is stable across the calls"
        );
        assert!(
            run.calls[2].host_to_device_bytes - run.calls[0].host_to_device_bytes < 16_384,
            "partitions={partitions}: no 16384 B re-upload after the first call: {:?}",
            run.calls
        );

        // Named gathers: the split GEMV launches all-gather the partial
        // outputs q (256 B) and y (32 B), each reaching every other partition,
        // while the relu stage broadcasts h (256 B) plus its 16 B fault record
        // from the first partition.
        let n = u64::from(partitions);
        let expected_partials_bytes = (256 + 32) * (n - 1);
        assert!(
            span.syncs.iter().any(|sync| {
                sync.kind == SpanSyncKind::PartialsAllGather
                    && sync.count > 0
                    && sync.bytes == expected_partials_bytes
            }),
            "partitions={partitions}: expected PartialsAllGather ({expected_partials_bytes} B) for q and y: {:?}",
            span.syncs
        );
        let expected_broadcast_bytes = (256 + 16) * (n - 1);
        assert!(
            span.syncs.iter().any(|sync| {
                sync.kind == SpanSyncKind::FirstBroadcast
                    && sync.count > 0
                    && sync.bytes == expected_broadcast_bytes
            }),
            "partitions={partitions}: expected FirstBroadcast ({expected_broadcast_bytes} B) for h and the relu fault record: {:?}",
            span.syncs
        );

        for (entry_name, kind, bytes) in [
            (
                &run.gemv_entries[0],
                SpanSyncKind::PartialsAllGather,
                256 * (n - 1),
            ),
            (
                &run.relu_entry,
                SpanSyncKind::FirstBroadcast,
                (256 + 16) * (n - 1),
            ),
            (
                &run.gemv_entries[1],
                SpanSyncKind::PartialsAllGather,
                32 * (n - 1),
            ),
        ] {
            let entry = span
                .entries
                .iter()
                .find(|entry| &entry.entry == entry_name)
                .unwrap_or_else(|| panic!("missing entry {entry_name}: {:?}", span.entries));
            assert!(
                entry
                    .syncs
                    .iter()
                    .any(|sync| sync.kind == kind && sync.bytes == bytes && sync.count > 0),
                "partitions={partitions}: missing {kind:?} ({bytes} B) for {entry_name}: {:?}",
                entry.syncs
            );
        }

        assert_eq!(
            run.output_bytes, reference.output_bytes,
            "partitions={partitions}: output bytes mismatch"
        );
    }
}
