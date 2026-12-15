//! Successful row-fill behavior through the registered host-tensor bridge entry.

use super::*;

#[test]
fn tensor_fill_row_broadcast_uses_registered_bridge_and_preserves_copy_modes() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-fill-row-broadcast-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );

        let receiver = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                DenseStorage::Values(vec![Value::Float(0.0); 6]),
                vec![2, 3],
            )
            .expect("receiver tensor"),
        ));
        let fill = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                DenseStorage::Values(vec![Value::Float(1.5), Value::Float(2.5)]),
                vec![2],
            )
            .expect("fill tensor"),
        ));
        let changed_fill = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                DenseStorage::Values(vec![Value::Float(4.5), Value::Float(5.5)]),
                vec![2],
            )
            .expect("changed fill tensor"),
        ));
        let (receiver_handle, fill_handle, changed_fill_handle) = with_bridge(arena, |state| {
            (
                tensor_handle(state, &receiver),
                tensor_handle(state, &fill),
                tensor_handle(state, &changed_fill),
            )
        });
        let entry = bridge_symbols()
            .into_iter()
            .find(|(name, _)| *name == device::TENSOR_FILL_ROW.name)
            .map(|(_, pointer)| pointer)
            .expect("row fill is registered in the JIT bridge");
        // SAFETY: this symbol has the TENSOR_FILL_ROW ABI declared in radix-mir-clif.
        let fill_row: unsafe extern "C" fn(*const Arena, i64, i64, i32) -> i64 =
            unsafe { std::mem::transmute(entry) };
        // SAFETY: both handles belong to the installed bridge and run arena.
        let bound = unsafe { fill_row(arena, receiver_handle, fill_handle, 1) };
        let mut failures = 0;
        if bound == receiver_handle {
            failures += 1;
        }
        let bound_values = with_bridge(arena, |state| {
            lookup_tensor(arena, state, bound)
                .borrow()
                .logical_values()
                .expect("bound values")
        });
        if bound_values
            != [
                Value::Float(1.5),
                Value::Float(1.5),
                Value::Float(1.5),
                Value::Float(2.5),
                Value::Float(2.5),
                Value::Float(2.5),
            ]
        {
            failures += 1;
        }
        let original_values = receiver.borrow().logical_values().expect("receiver values");
        if original_values != vec![Value::Float(0.0); 6] {
            failures += 1;
        }

        // SAFETY: both handles remain live in this installed bridge.
        let dropped = unsafe { fill_row(arena, receiver_handle, changed_fill_handle, 0) };
        if dropped != receiver_handle {
            failures += 1;
        }
        let dropped_values = receiver.borrow().logical_values().expect("dropped values");
        if dropped_values
            != [
                Value::Float(4.5),
                Value::Float(4.5),
                Value::Float(4.5),
                Value::Float(5.5),
                Value::Float(5.5),
                Value::Float(5.5),
            ]
        {
            failures += 1;
        }
        let bound_after_drop = with_bridge(arena, |state| {
            lookup_tensor(arena, state, bound)
                .borrow()
                .logical_values()
                .expect("bound result remains live")
        });
        if bound_after_drop != bound_values {
            failures += 1;
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        failures
    }

    // SAFETY: entry obeys the runtime ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

/// Softmax VJP's host `SumAxis` keeps boxed `Values` when the reduced f64 cells
/// do not round-trip through the requested f32 result kind. Row fill must still
/// broadcast those cells into a typed f32 receiver (shape-compatible prefix).
#[test]
fn tensor_fill_row_broadcast_accepts_values_fill_into_f32_receiver() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-fill-row-values-into-f32-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );

        // 1.1 and 2.2 are not exact binary32 when stored as f64 carriers, so
        // `from_values_exact(..., Some(F32))` would keep `Values` (kind None).
        let fill_cells = vec![Value::Float(1.1), Value::Float(2.2)];
        assert!(
            DenseStorage::from_values_exact(fill_cells.clone(), Some(DenseKind::F32))
                .kind()
                .is_none(),
            "fixture requires Values fill (kind None)"
        );

        let receiver = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(DenseStorage::zeros(DenseKind::F32, 4), vec![2, 2])
                .expect("f32 receiver"),
        ));
        let fill = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                DenseStorage::from_values_exact(fill_cells, Some(DenseKind::F32)),
                vec![2],
            )
            .expect("values fill"),
        ));
        assert_eq!(receiver.borrow().data.kind(), Some(DenseKind::F32));
        assert_eq!(fill.borrow().data.kind(), None);

        let (receiver_handle, fill_handle) = with_bridge(arena, |state| {
            (tensor_handle(state, &receiver), tensor_handle(state, &fill))
        });
        let entry = bridge_symbols()
            .into_iter()
            .find(|(name, _)| *name == device::TENSOR_FILL_ROW.name)
            .map(|(_, pointer)| pointer)
            .expect("row fill is registered in the JIT bridge");
        // SAFETY: this symbol has the TENSOR_FILL_ROW ABI declared in radix-mir-clif.
        let fill_row: unsafe extern "C" fn(*const Arena, i64, i64, i32) -> i64 =
            unsafe { std::mem::transmute(entry) };
        // SAFETY: both handles belong to the installed bridge and run arena.
        let bound = unsafe { fill_row(arena, receiver_handle, fill_handle, 1) };
        let bound_values = with_bridge(arena, |state| {
            lookup_tensor(arena, state, bound)
                .borrow()
                .logical_values()
                .expect("bound values")
        });
        let mut failures = i32::from(bound == receiver_handle);
        if bound_values
            != [
                Value::Float(1.1),
                Value::Float(1.1),
                Value::Float(2.2),
                Value::Float(2.2),
            ]
        {
            failures += 1;
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        failures
    }

    // SAFETY: entry obeys the runtime ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}
