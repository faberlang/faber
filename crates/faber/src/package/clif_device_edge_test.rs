//! The host bridge's lazy tensor edge views: a shift records a displacement on the receiver's
//! coordinate space and a built-in resolution records its policy, both without copying storage.
//!
//! The cells and holes each view reports are checked against `radix_mir_values::tensor_edge`, the
//! descriptor helpers the runner reads through, so the bridge cannot drift from the oracle.

use super::*;

#[test]
fn shifted_views_resolve_edges_with_the_runner_descriptor_mapping() {
    use radix_mir_values::tensor_edge::{BuiltinEdgePolicy, resolve_builtin, resolve_optional};

    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-edge-shift-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let cells = [1.0, 2.0, 3.0, 4.0].map(Value::Float);
        let typed = |shape: Vec<i64>| {
            Rc::new(RefCell::new(
                TensorValue::try_contiguous_typed(
                    radix_mir_values::dense::DenseStorage::Values(cells.to_vec()),
                    shape,
                )
                .expect("typed tensor"),
            ))
        };
        let source = typed(vec![2, 2]);
        let flat = typed(vec![4]);
        let handle = with_bridge(arena, |state| tensor_handle(state, &source));
        let flat_handle = with_bridge(arena, |state| tensor_handle(state, &flat));
        let shift_list = |shift: &[i64]| {
            let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
            for offset in shift {
                // SAFETY: fresh live list handle; the cells are in range.
                unsafe { push_cell(arena, list, abi::TAG_INT as i32, *offset) };
            }
            list
        };
        let shifted = |tensor: i64, shift: &[i64]| {
            // SAFETY: the tensor handle and the fresh list are live for this run.
            unsafe { tensor_shift(arena, tensor, shift_list(shift)) }
        };
        let resolved = |tensor: i64, policy: BuiltinEdgePolicy| {
            let code = match policy {
                BuiltinEdgePolicy::Clamp => 0,
                BuiltinEdgePolicy::Reflect => 1,
                BuiltinEdgePolicy::Wrap => 2,
            };
            // SAFETY: the shifted view handle is live for this run.
            unsafe { tensor_limes_builtin(arena, tensor, code) }
        };
        let read = |tensor: i64, index: usize| {
            with_bridge(arena, |state| {
                let tensor = lookup_tensor(arena, state, tensor);
                tensor.borrow().value_at(index)
            })
        };

        // Negative, zero, oversized, mixed-axis and rank-2 displacements all resolve through the
        // descriptor helpers the runner uses, so the bridge reports the same cells and the same
        // absent built-in reads.
        for policy in [
            BuiltinEdgePolicy::Clamp,
            BuiltinEdgePolicy::Reflect,
            BuiltinEdgePolicy::Wrap,
        ] {
            for shift in [[-1_i64, 0], [-2, 3], [0, 0], [5, -4], [1, 0], [0, 1]] {
                let view = resolved(shifted(handle, &shift), policy);
                for index in 0..4 {
                    let coordinate = [
                        i128::try_from(index / 2).expect("ordinal fits"),
                        i128::try_from(index % 2).expect("ordinal fits"),
                    ];
                    let expected =
                        resolve_builtin(policy, &coordinate, &shift.map(i128::from), &[2, 2]);
                    let actual = read(view, index);
                    match expected {
                        Some(mapped) if mapped.len() == 2 => assert_eq!(
                            actual,
                            Some(cells[mapped[0] * 2 + mapped[1]].clone()),
                            "{policy:?} {shift:?} cell {index}"
                        ),
                        None => assert_eq!(actual, None, "{policy:?} {shift:?} cell {index}"),
                        Some(mapped) => panic!("{policy:?} {shift:?} mapped {mapped:?}"),
                    }
                }
            }
            for shift in [-2_i64, 0, 5] {
                let view = resolved(shifted(flat_handle, &[shift]), policy);
                for index in 0..4_usize {
                    let expected = resolve_builtin(
                        policy,
                        &[i128::try_from(index).expect("ordinal fits")],
                        &[i128::from(shift)],
                        &[4],
                    );
                    let actual = read(view, index);
                    match expected {
                        Some(mapped) if mapped.len() == 1 => {
                            assert_eq!(actual, Some(cells[mapped[0]].clone()));
                        }
                        None => assert_eq!(actual, None),
                        Some(mapped) => panic!("{policy:?} {shift:?} mapped {mapped:?}"),
                    }
                }
            }
        }

        // An unresolved shift is an optional hole, the coalesce lift's input.
        for shift in [[-2_i64, 0], [5, -4]] {
            let view = shifted(handle, &shift);
            for index in 0..4 {
                let coordinate = [
                    i128::try_from(index / 2).expect("ordinal fits"),
                    i128::try_from(index % 2).expect("ordinal fits"),
                ];
                let expected = resolve_optional(&coordinate, &shift.map(i128::from), &[2, 2]);
                match expected {
                    Some(mapped) if mapped.len() == 2 => assert_eq!(
                        read(view, index),
                        Some(cells[mapped[0] * 2 + mapped[1]].clone())
                    ),
                    None => assert_eq!(read(view, index), Some(Value::Nil)),
                    Some(mapped) => panic!("{shift:?} mapped {mapped:?}"),
                }
            }
        }

        // A shift is a new descriptor over the receiver's storage: the receiver keeps its cells.
        with_bridge(arena, |state| {
            let source = lookup_tensor(arena, state, handle);
            let source = source.borrow();
            assert!(source.edge_ops.is_empty());
            assert_eq!(
                (0..4)
                    .map(|index| source.value_at(index).expect("source cell"))
                    .collect::<Vec<_>>(),
                cells.to_vec()
            );
        });
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn coalesce_lift_fills_the_holes_of_an_unresolved_shifted_view() {
    use radix_mir_values::tensor_edge::resolve_optional;

    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-edge-coalesce-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let cells = [1.0, 2.0, 3.0, 4.0].map(Value::Float);
        let source = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                radix_mir_values::dense::DenseStorage::Values(cells.to_vec()),
                vec![2, 2],
            )
            .expect("typed tensor"),
        ));
        let handle = with_bridge(arena, |state| tensor_handle(state, &source));
        let shift = [-1_i64, 0];
        let shift_list = faber_rt_clif::__faber_clif_v1_list_new(arena);
        for offset in shift {
            // SAFETY: fresh live list handle; the cells are in range.
            unsafe { push_cell(arena, shift_list, abi::TAG_INT as i32, offset) };
        }
        // SAFETY: the tensor handle and the fresh list are live for this run.
        let view = unsafe { tensor_shift(arena, handle, shift_list) };
        let fill = 9.0_f64;
        let fill_bits = i64::from_ne_bytes(fill.to_bits().to_ne_bytes());
        // SAFETY: opcode 20 is the coalesce lift; the view and the broadcast scalar are live.
        let filled = unsafe {
            tensor_arithmetic(
                arena,
                20,
                abi::TAG_TENSOR as i32,
                view,
                abi::TAG_FLOAT as i32,
                fill_bits,
                abi::device::DENSE_KIND_F32,
            )
        };

        // The lift reads the shifted view as an optional cell, so each hole comes from
        // `resolve_optional` and every present cell keeps the receiver's value.
        for index in 0..4_usize {
            let coordinate = [
                i128::try_from(index / 2).expect("ordinal fits"),
                i128::try_from(index % 2).expect("ordinal fits"),
            ];
            let expected = match resolve_optional(&coordinate, &shift.map(i128::from), &[2, 2]) {
                Some(mapped) if mapped.len() == 2 => cells[mapped[0] * 2 + mapped[1]].clone(),
                None => Value::Float(fill),
                Some(mapped) => panic!("{shift:?} mapped {mapped:?}"),
            };
            let actual = with_bridge(arena, |state| {
                let tensor = lookup_tensor(arena, state, filled);
                tensor.borrow().value_at(index)
            });
            assert_eq!(actual, Some(expected), "coalesced cell {index}");
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}
