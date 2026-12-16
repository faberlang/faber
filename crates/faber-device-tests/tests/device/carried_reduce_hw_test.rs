//! Sequential carried-state reductions execute from source on the device: the
//! `corpus/device/carried-reduce-device` kernels lower through the real CPU/Metal
//! session dispatcher (update, unchanged carry, `stop`, and rank-two lockstep
//! over runtime extents), and the run receipt proves each outcome came from a
//! KIR launch rather than the host.

use super::*;
use crate::package::mir::{
    CpuDeviceShape, cpu_device_registry, open_device_session, session_dispatcher,
    system_device_registry, with_lowered_package_mir,
};
use radix::module::driver::Config;
use radix::program::mir::DeviceSelection;
use std::path::{Path, PathBuf};

fn package() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/device/carried-reduce-device")
}

/// Build the same session/image/dispatcher as the JIT launch path, handing the
/// callback every compute kernel by source name without running a host program.
pub(super) fn with_kernels<R>(
    package: &Path,
    device: DeviceSelection,
    run: impl FnOnce(Rc<RefCell<SessionKernelDispatcher>>, Vec<(MirFunctionId, String)>) -> R,
) -> Option<R> {
    let mut registry = match device {
        DeviceSelection::Cpu => cpu_device_registry(std::num::NonZeroU32::new(2)),
        DeviceSelection::Metal => system_device_registry(),
        _ => unreachable!("fixture only selects CPU or Metal"),
    };
    let admitted =
        match open_device_session(package, device, &mut registry, CpuDeviceShape::default()) {
            Ok(admitted) => admitted,
            Err(diagnostics)
                if device == DeviceSelection::Metal
                    && diagnostics.iter().any(|diagnostic| {
                        matches!(
                            diagnostic.diagnostic_id,
                            Some(
                                radix::module::diagnostics::DiagnosticId::DeviceNoneAdmitted
                                    | radix::module::diagnostics::DiagnosticId::DeviceUnavailable
                            )
                        )
                    }) =>
            {
                eprintln!("no Metal device: skipped");
                return None;
            }
            Err(diagnostics) => panic!("device admission failed: {diagnostics:?}"),
        };
    Some(
        with_lowered_package_mir(&Config::default(), package, |lowered| {
            let kernels: Vec<(MirFunctionId, String)> = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter(|function| {
                    function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
                })
                .filter_map(|function| {
                    function
                        .name
                        .map(|name| (function.id, lowered.interner.resolve(name).to_owned()))
                })
                .collect();
            let session = session_dispatcher(package, admitted, lowered, &lowered.validated)
                .unwrap_or_else(|diagnostics| panic!("device image failed: {diagnostics:?}"));
            let result = run(Rc::clone(&session.dispatcher), kernels);
            session
                .dispatcher
                .borrow_mut()
                .finish()
                .expect("finish session");
            result
        })
        .unwrap_or_else(|diagnostics| panic!("source lowering failed: {diagnostics:?}")),
    )
}

fn floats(values: &[f32]) -> Value {
    floats_shaped(values, vec![values.len() as i64])
}

fn floats_shaped(values: &[f32], shape: Vec<i64>) -> Value {
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(DenseStorage::F32(values.to_vec()), shape)
            .expect("tensor"),
    )))
}

fn kernel(kernels: &[(MirFunctionId, String)], name: &str) -> MirFunctionId {
    kernels
        .iter()
        .find(|(_, kernel)| kernel == name)
        .map(|(id, _)| *id)
        .unwrap_or_else(|| panic!("source kernel {name}"))
}

fn fold(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    function: MirFunctionId,
    args: &mut [Value],
) -> f64 {
    assert!(
        dispatcher
            .borrow_mut()
            .dispatch(function, args, Span::default())
            .expect("carried fold dispatch")
            .is_none(),
        "a single-lane fold kernel stores into its `mut` output"
    );
    let Value::Tensor(out) = &args[args.len() - 1] else {
        panic!("mut tensor output")
    };
    let cell = out
        .borrow()
        .value_at_coordinates(&[0])
        .expect("host read downloads the result");
    let Value::Float(value) = cell else {
        panic!("float result")
    };
    value
}

fn assert_folds(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    kernels: &[(MirFunctionId, String)],
) {
    let xs = floats(&[1.0, 2.0, 3.0, 4.0]);
    let xs2 = floats_shaped(&[1.0, 2.0, 3.0, 4.0], vec![2, 2]);
    let ys2 = floats_shaped(&[10.0, 10.0, 10.0, 10.0], vec![2, 2]);

    let mut update = [xs.clone(), floats(&[0.0])];
    assert_eq!(
        fold(dispatcher, kernel(kernels, "update_fold"), &mut update),
        10.0
    );

    let mut unchanged = [xs.clone(), floats(&[0.0])];
    assert_eq!(
        fold(
            dispatcher,
            kernel(kernels, "unchanged_fold"),
            &mut unchanged
        ),
        5.0
    );

    let mut stop = [xs.clone(), floats(&[0.0])];
    assert_eq!(
        fold(dispatcher, kernel(kernels, "stop_fold"), &mut stop),
        3.0
    );

    let mut lockstep = [xs2, ys2, floats(&[0.0])];
    assert_eq!(
        fold(dispatcher, kernel(kernels, "lockstep_fold"), &mut lockstep),
        100.0
    );

    let receipt = dispatcher.borrow().receipt();
    assert!(
        receipt
            .kir_launches
            .iter()
            .any(|(_, _, _, calls)| *calls >= 1),
        "a fold result must come from a KIR launch: {:?}",
        receipt.kir_launches
    );
    assert!(receipt.old_path.is_empty(), "no old-path launch rows");
}

#[test]
fn carried_reduce_runs_source_to_cpu_kir_with_a_launch_receipt() {
    with_kernels(&package(), DeviceSelection::Cpu, |dispatcher, kernels| {
        assert_folds(&dispatcher, &kernels);
    })
    .expect("CPU session");
}

#[test]
fn carried_reduce_runs_source_to_metal_kir_with_a_launch_receipt() {
    let Some(()) = with_kernels(&package(), DeviceSelection::Metal, |dispatcher, kernels| {
        assert_folds(&dispatcher, &kernels);
    }) else {
        eprintln!("no Metal device: skipped");
        return;
    };
}
