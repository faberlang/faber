//! A static axis permutation keeps storage identity on the CLIF host bridge: the view reads
//! the permuted cells through the source's backing, `.materialize()` copies logical order, and
//! the inverse map restores the source shape and cells.

use super::*;

#[test]
fn permute_shares_storage_and_the_inverse_map_restores_the_source() {
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-permute-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let source = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                radix_mir_values::dense::DenseStorage::F32(
                    (1..=24).map(|cell| cell as f32).collect(),
                ),
                vec![2, 3, 4],
            )
            .expect("typed tensor"),
        ));
        // Output axis k reads source axis `axes[k]`: out[o0, o1, o2] = source[o1, o2, o0].
        let forward = [2_i64, 0, 1];
        let inverse = [1_i64, 2, 0];
        let source_cells: Vec<_> = (1..=24).map(|cell| Value::Float(f64::from(cell))).collect();
        let permuted_cells: Vec<_> = (0..24_i32)
            .map(|index| {
                let (o0, rest) = (index / 6, index % 6);
                let (o1, o2) = (rest / 3, rest % 3);
                Value::Float(f64::from(1 + o1 * 12 + o2 * 4 + o0))
            })
            .collect();
        let handle = with_bridge(arena, |state| tensor_handle(state, &source));
        // SAFETY: handles remain live in this run's arena and bridge registry, and each axes
        // array outlives its call.
        let (view, copy, restored) = unsafe {
            let view = tensor_permute(arena, handle, forward.as_ptr(), forward.len() as i64);
            let copy = tensor_materialize(arena, view);
            let restored = tensor_permute(arena, view, inverse.as_ptr(), inverse.len() as i64);
            (view, copy, restored)
        };
        with_bridge(arena, |state| {
            let view = lookup_tensor(arena, state, view);
            let copy = lookup_tensor(arena, state, copy);
            let restored = lookup_tensor(arena, state, restored);
            let cells = |tensor: &Rc<RefCell<TensorValue>>| {
                (0..24)
                    .map(|index| tensor.borrow().value_at(index).expect("cell"))
                    .collect::<Vec<_>>()
            };
            assert_eq!(view.borrow().shape, [4, 2, 3]);
            assert_eq!(view.borrow().strides, [1, 12, 4]);
            assert!(!view.borrow().is_contiguous());
            assert_eq!(cells(&view), permuted_cells);
            assert!(std::sync::Arc::ptr_eq(
                &source.borrow().data,
                &view.borrow().data
            ));
            assert_eq!(copy.borrow().shape, [4, 2, 3]);
            assert_eq!(copy.borrow().strides, [6, 3, 1]);
            assert!(copy.borrow().is_contiguous());
            assert_eq!(cells(&copy), permuted_cells);
            assert!(!std::sync::Arc::ptr_eq(
                &source.borrow().data,
                &copy.borrow().data
            ));
            assert_eq!(restored.borrow().shape, [2, 3, 4]);
            assert!(restored.borrow().is_contiguous());
            assert_eq!(cells(&restored), source_cells);
            assert!(std::sync::Arc::ptr_eq(
                &source.borrow().data,
                &restored.borrow().data
            ));
        });
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}
