//! Packed bridge exports synchronize before reading, including view windows.
use super::*;
use radix_mir_values::kernel_dispatch::{DeviceToken, ElementRange, KernelDispatcher};
use std::cell::Cell;

thread_local! { static MODE: Cell<u8> = const { Cell::new(0) }; }

struct Download {
    data: std::sync::Arc<radix_mir_values::dense::DenseCell>,
    fail: bool,
}
impl KernelDispatcher for Download {
    fn dispatch(
        &mut self,
        _: radix_mir::MirFunctionId,
        _: &mut [Value],
        _: Span,
    ) -> Result<Option<Value>, radix_mir_values::RunnerError> {
        Ok(None)
    }
    fn make_host_current(
        &mut self,
        _: DeviceToken,
        _: ElementRange,
    ) -> Result<(), radix_mir_values::RunnerError> {
        if self.fail {
            return Err(radix_mir_values::RunnerError::internal(
                Span::default(),
                "packed download failed",
            ));
        }
        // The stale host row starts at zero; the device supplies the value 5.
        assert!(self.data.set(4, &Value::Int(5)));
        Ok(())
    }
}

unsafe extern "C" fn export_entry(pointer: *const std::ffi::c_void) -> i32 {
    let arena = unsafe { &*pointer.cast::<Arena>() };
    install_host_tensors(
        Vec::new(),
        PathBuf::from("packed-residency"),
        FailureRendering {
            mode: radix::services::DiagnosticMode::Normal,
            pack: None,
        },
    );
    let mode = MODE.with(Cell::get);
    let base = TensorValue::packed_zeros(6, false, &[3, 4]).unwrap();
    let view = if mode & 16 != 0 {
        base.sliced_axis_zero(0, 3, 2).unwrap()
    } else if mode & 4 != 0 {
        base.sliced_axis_zero(1, 2, 1).unwrap()
    } else {
        base.clone()
    };
    let hook = Rc::new(RefCell::new(Download {
        data: base.data.clone(),
        fail: mode & 2 != 0,
    }));
    base.mark_device_resident(DeviceToken(7), hook, false);
    let handle = with_bridge(arena, |state| {
        tensor_handle(state, &Rc::new(RefCell::new(view)))
    });
    let list = unsafe {
        if mode & 1 == 0 {
            packed_tensor_to_words(arena, handle)
        } else {
            packed_tensor_to_bytes(arena, handle, i32::from(mode & 8 == 0))
        }
    };
    let cells = unsafe { list_cells(arena, list) };
    let values: Vec<i64> = cells.into_iter().map(|(_, v)| v).collect();
    let expected = match (mode & 1, mode & 4) {
        (0, 0) => vec![0, 5, 0],
        (0, _) => vec![5],
        (_, 0) => vec![0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0],
        _ => vec![0, 0, 0, 5],
    };
    let expected = if mode & 16 != 0 {
        if mode & 1 == 0 {
            vec![0, 0]
        } else {
            vec![0; 8]
        }
    } else {
        expected
    };
    let expected = if mode & 9 == 9 {
        expected
            .chunks(4)
            .flat_map(|chunk| chunk.iter().rev().copied())
            .collect()
    } else {
        expected
    };
    i32::from(values != expected)
}

#[test]
fn packed_tensor_exports_download_view_windows_and_propagate_failures() {
    const CASE: &str = "FABER_PACKED_RESIDENCY_CASE";
    if let Ok(value) = std::env::var(CASE) {
        let mode = value.parse().unwrap();
        MODE.with(|slot| slot.set(mode));
        unsafe { faber_rt_clif::run_program(Vec::new(), export_entry) };
        return;
    }
    for mode in [0, 1, 4, 5, 9, 13, 16, 17] {
        MODE.with(|slot| slot.set(mode));
        let status = unsafe { faber_rt_clif::run_program(Vec::new(), export_entry) };
        assert_eq!(status, 0, "mode {mode}");
    }
    for mode in [2, 3, 6, 7, 11, 15, 18, 19, 27] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "package::clif_device::packed_residency_test::packed_tensor_exports_download_view_windows_and_propagate_failures",
                "--nocapture",
            ])
            .env(CASE, mode.to_string())
            .output()
            .unwrap();
        assert!(!output.status.success(), "mode {mode}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("packed download failed"),
            "mode {mode}: {:?}",
            output
        );
    }
}

unsafe extern "C" fn rank_one_slice_entry(pointer: *const std::ffi::c_void) -> i32 {
    let arena = unsafe { &*pointer.cast::<Arena>() };
    install_host_tensors(
        Vec::new(),
        PathBuf::from("packed-rank-one-slice"),
        FailureRendering {
            mode: radix::services::DiagnosticMode::Normal,
            pack: None,
        },
    );
    let tensor = TensorValue::packed_zeros(6, false, &[4]).unwrap();
    let handle = with_bridge(arena, |state| {
        tensor_handle(state, &Rc::new(RefCell::new(tensor)))
    });
    unsafe {
        tensor_slice(arena, handle, 0, 4, 1);
    }
    0
}

#[test]
fn packed_tensor_rank_one_full_slice_is_refused() {
    let tensor = TensorValue::packed_zeros(6, false, &[4]).unwrap();
    assert!(tensor.sliced_axis_zero(0, 4, 1).is_none());
    const CASE: &str = "FABER_PACKED_RANK_ONE_SLICE";
    if std::env::var_os(CASE).is_some() {
        unsafe { faber_rt_clif::run_program(Vec::new(), rank_one_slice_entry) };
        return;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "package::clif_device::packed_residency_test::packed_tensor_rank_one_full_slice_is_refused",
            "--nocapture",
        ])
        .env(CASE, "1")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("tensor slice view crosses packed row padding")
    );
}
