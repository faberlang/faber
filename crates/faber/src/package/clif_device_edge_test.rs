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

#[test]
fn resolved_edge_views_read_through_get_flatten_and_materialize() {
    use radix_mir_values::tensor_edge::{BuiltinEdgePolicy, resolve_builtin};

    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-edge-get-flatten-test"),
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
        let expected_cell = |policy: BuiltinEdgePolicy, shift: [i64; 2], index: usize| {
            let coordinate = [
                i128::try_from(index / 2).expect("ordinal fits"),
                i128::try_from(index % 2).expect("ordinal fits"),
            ];
            let mapped = resolve_builtin(policy, &coordinate, &shift.map(i128::from), &[2, 2])
                .expect("a built-in policy always maps");
            assert_eq!(mapped.len(), 2, "{policy:?} {shift:?}");
            cells[mapped[0] * 2 + mapped[1]].clone()
        };
        let float_bits = |value: &Value| {
            let Value::Float(bits) = value else {
                panic!("an edge view cell is a float");
            };
            i64::from_ne_bytes(bits.to_bits().to_ne_bytes())
        };

        // A resolved view reports the same cells through `TensorGet`, `TensorFlatten` and
        // `TensorMaterialize`, not only through `value_at`.
        for policy in [
            BuiltinEdgePolicy::Clamp,
            BuiltinEdgePolicy::Reflect,
            BuiltinEdgePolicy::Wrap,
        ] {
            for shift in [[-1_i64, 0], [-2, 3], [0, 0], [5, -4], [1, 0], [0, 1]] {
                let view = resolved(shifted(handle, &shift), policy);
                // SAFETY: the view and the fresh list are live for this run.
                let flattened = unsafe { tensor_flatten(arena, view, abi::TAG_FLOAT as i32) };
                // SAFETY: flatten returns a fresh live list.
                let flattened = unsafe { list_cells(arena, flattened) };
                for index in 0..4_usize {
                    let expected = expected_cell(policy, shift, index);
                    // `TensorGet` reads one coordinate at the view's own shape.
                    let coordinate = faber_rt_clif::__faber_clif_v1_list_new(arena);
                    for axis in [index / 2, index % 2] {
                        let axis = i64::try_from(axis).expect("ordinal fits");
                        // SAFETY: fresh live list handle; the cell is in range.
                        unsafe { push_cell(arena, coordinate, abi::TAG_INT as i32, axis) };
                    }
                    // SAFETY: the view and the fresh coordinate list are live for this run.
                    let read = unsafe { tensor_get(arena, view, coordinate) };
                    assert_eq!(
                        read,
                        float_bits(&expected),
                        "{policy:?} {shift:?} get {index}"
                    );
                    // `TensorFlatten` walks the whole view in logical order.
                    assert_eq!(
                        flattened[index],
                        (abi::TAG_FLOAT as i32, float_bits(&expected)),
                        "{policy:?} {shift:?} flatten {index}"
                    );
                }
                // `TensorMaterialize` copies the resolved view's storage.
                // SAFETY: the view handle is live for this run.
                let materialized = unsafe { tensor_materialize(arena, view) };
                // SAFETY: materialize and flatten return fresh live handles.
                let materialized =
                    unsafe { tensor_flatten(arena, materialized, abi::TAG_FLOAT as i32) };
                // SAFETY: flatten returns a fresh live list.
                let materialized = unsafe { list_cells(arena, materialized) };
                for index in 0..4_usize {
                    let expected = expected_cell(policy, shift, index);
                    assert_eq!(
                        materialized[index],
                        (abi::TAG_FLOAT as i32, float_bits(&expected)),
                        "{policy:?} {shift:?} materialize {index}"
                    );
                }
            }
        }

        // A second shift chains onto a resolved view: the newest displacement resolves while the
        // earlier one keeps its policy. [[1,2],[3,4]] clamp-shifted(-1,0) is [[1,2],[1,2]], and
        // wrapping it by (0,1) is [[2,1],[2,1]].
        let chained = resolved(
            shifted(
                resolved(shifted(handle, &[-1, 0]), BuiltinEdgePolicy::Clamp),
                &[0, 1],
            ),
            BuiltinEdgePolicy::Wrap,
        );
        // SAFETY: the chained view and the fresh list are live for this run.
        let chained = unsafe { tensor_flatten(arena, chained, abi::TAG_FLOAT as i32) };
        // SAFETY: flatten returns a fresh live list.
        let chained = unsafe { list_cells(arena, chained) };
        let expected = [2.0, 1.0, 2.0, 1.0].map(Value::Float);
        for (index, value) in expected.iter().enumerate() {
            assert_eq!(
                chained[index],
                (abi::TAG_FLOAT as i32, float_bits(value)),
                "chained cell {index}"
            );
        }

        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn test_partitions_propagate_to_admitted_cpu_session() {
    let path = std::path::Path::new("case.fab");
    let one = super::open_case_cpu_session(
        path,
        std::num::NonZeroU32::new(2),
        std::num::NonZeroU32::new(1).expect("nonzero"),
        false,
        false,
    )
    .expect("admit 1-partition CPU case session");
    assert_eq!(one.partition_count, 1);

    let two = super::open_case_cpu_session(
        path,
        std::num::NonZeroU32::new(2),
        std::num::NonZeroU32::new(2).expect("nonzero"),
        true,
        false,
    )
    .expect("admit 2-partition CPU case session");
    assert_eq!(two.partition_count, 2);
    assert!(two.deterministic_kernels);
}

#[test]
fn custom_edge_views_resolve_their_callbacks_through_the_bridge() {
    use radix_mir_values::tensor_edge::{
        CustomEdgePolicyError, CustomEdgeValueError, custom_edge_error,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    static REMAPS: AtomicUsize = AtomicUsize::new(0);
    static TRANSFORMS: AtomicUsize = AtomicUsize::new(0);
    /// The policy's `remap`: a displaced coordinate past the axis maps to axis zero.
    unsafe extern "C" fn remap(arena: *const Arena, _env: i64, receiver: i64, _coord: i64) -> i64 {
        REMAPS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: receiver is the live source tensor handle for this test.
        let bits = unsafe { super::cells::tensor_index(arena, receiver, 0) };
        assert_eq!(f64::from_bits(bits as u64), 1.0);
        // SAFETY: generated code passes its live root arena.
        let arena = unsafe { &*arena };
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        // SAFETY: fresh live list handle.
        unsafe { push_cell(arena, list, abi::TAG_INT as i32, 0) };
        list as i64
    }
    /// The policy's `transform`: negate the selected cell.
    unsafe extern "C" fn transform(
        _arena: *const Arena,
        _env: i64,
        _receiver: i64,
        _coord: i64,
        value: f64,
    ) -> f64 {
        TRANSFORMS.fetch_add(1, Ordering::Relaxed);
        -value
    }
    /// A remap that returns a coordinate outside its axis.
    unsafe extern "C" fn refused(
        arena: *const Arena,
        _env: i64,
        _receiver: i64,
        _coord: i64,
    ) -> i64 {
        // SAFETY: generated code passes its live root arena.
        let arena = unsafe { &*arena };
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        // SAFETY: fresh live list handle.
        unsafe { push_cell(arena, list, abi::TAG_INT as i32, 7) };
        list as i64
    }

    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-edge-custom-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let cells = [1.0, 2.0, 3.0].map(Value::Float);
        let source = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                radix_mir_values::dense::DenseStorage::Values(cells.to_vec()),
                vec![3],
            )
            .expect("typed tensor"),
        ));
        let handle = with_bridge(arena, |state| tensor_handle(state, &source));
        let shift_list = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: fresh live list handle; the cell is in range.
        unsafe { push_cell(arena, shift_list, abi::TAG_INT as i32, 1) };
        // SAFETY: the tensor handle and the fresh list are live for this run.
        let shifted = unsafe { tensor_shift(arena, handle, shift_list) };
        // SAFETY: the shifted view is live, `remap` is this image's callback, and the transform
        // address is its second stage.
        let resolved = unsafe {
            tensor_limes_custom(
                arena,
                shifted,
                handle,
                remap as *const u8,
                transform as *const u8,
            )
        };
        let read = |tensor: i64, index: usize| {
            let tensor = with_bridge(arena, |state| lookup_tensor(arena, state, tensor));
            let snapshot = tensor.borrow().clone();
            super::cells::bridge_read(arena, &snapshot, index)
        };

        // Shifted by one, read through the custom policy: two in-bounds cells bypass both
        // callbacks and the last one remaps to cell zero and is negated.
        assert_eq!(read(resolved, 0), Some(Value::Float(2.0)));
        assert_eq!(read(resolved, 1), Some(Value::Float(3.0)));
        assert_eq!(REMAPS.load(Ordering::Relaxed), 0);
        assert_eq!(TRANSFORMS.load(Ordering::Relaxed), 0);
        // SAFETY: resolved is a live view and index 2 is in bounds.
        let bits = unsafe { super::cells::tensor_index(arena, resolved, 2) };
        assert_eq!(f64::from_bits(bits as u64), -1.0);
        assert_eq!(REMAPS.load(Ordering::Relaxed), 1);
        assert_eq!(TRANSFORMS.load(Ordering::Relaxed), 1);

        // A policy that declares only `remap` keeps the selected cell unchanged: no transform
        // shim travels with the view.
        let shift_list = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: fresh live list handle; the cell is in range.
        unsafe { push_cell(arena, shift_list, abi::TAG_INT as i32, 1) };
        // SAFETY: a second shifted view of the same source is live for this run.
        let remap_only_shift = unsafe { tensor_shift(arena, handle, shift_list) };
        // SAFETY: the shifted view is live and the transform is deliberately absent.
        let remap_only = unsafe {
            tensor_limes_custom(
                arena,
                remap_only_shift,
                handle,
                remap as *const u8,
                std::ptr::null(),
            )
        };
        assert_eq!(read(remap_only, 2), Some(Value::Float(1.0)));
        assert_eq!(REMAPS.load(Ordering::Relaxed), 2);
        assert_eq!(TRANSFORMS.load(Ordering::Relaxed), 1);

        // Scalar broadcast uses the lift operand path and reenters the bridge on the edge.
        let lifted = unsafe {
            super::lift::tensor_lift(
                arena,
                0,
                abi::TAG_TENSOR as i32,
                resolved,
                abi::TAG_FLOAT as i32,
                1.0_f64.to_bits() as i64,
                device::DENSE_KIND_F64,
            )
        };
        for (index, expected) in [3.0, 4.0, 0.0].into_iter().enumerate() {
            assert_eq!(read(lifted, index), Some(Value::Float(expected)));
        }

        // Flatten must release the bridge before the remap reenters tensor_index.
        // SAFETY: both views and the returned lists are live for this run.
        let flattened = unsafe { tensor_flatten(arena, resolved, abi::TAG_FLOAT as i32) };
        let cells = unsafe { list_cells(arena, flattened) };
        assert_eq!(
            cells
                .iter()
                .map(|(_, bits)| f64::from_bits(*bits as u64))
                .collect::<Vec<_>>(),
            vec![2.0, 3.0, -1.0]
        );
        // SAFETY: the remap-only view is also live.
        let flattened = unsafe { tensor_flatten(arena, remap_only, abi::TAG_FLOAT as i32) };
        let cells = unsafe { list_cells(arena, flattened) };
        assert_eq!(
            cells
                .iter()
                .map(|(_, bits)| f64::from_bits(*bits as u64))
                .collect::<Vec<_>>(),
            vec![2.0, 3.0, 1.0]
        );

        // Both consumers must release the bridge before invoking the reentrant policy.
        // SAFETY: these view handles remain live for the duration of the run.
        assert_eq!(unsafe { tensor_mean(arena, resolved) }, 4.0 / 3.0);
        assert_eq!(unsafe { tensor_whole_eq(arena, resolved, resolved) }, 1);
        assert_eq!(unsafe { tensor_whole_eq(arena, resolved, remap_only) }, 0);

        // Row consumers must also release the bridge for source and affine views.
        // SAFETY: all handles belong to this live bridge.
        let norm = unsafe { super::tensor_rows::tensor_rows(arena, resolved, 5, 0, 0.0, 0, 0) };
        assert_eq!(f64::from_bits(norm as u64), 14.0_f64.sqrt());
        let normalized =
            unsafe { super::tensor_rows::tensor_rows(arena, handle, 2, 0, 0.0, resolved, 0) };
        assert!(matches!(read(normalized, 2), Some(Value::Float(value)) if value < 0.0));

        // Both reductions and copy must release bridge state before the callback reenters.
        // SAFETY: the view handle and the destination remain live during this run.
        let sum = unsafe { super::cells::tensor_sum(arena, resolved, device::DENSE_KIND_F64) };
        assert_eq!(f64::from_bits(sum as u64), 4.0);
        // SAFETY: the custom view is live and no identity is needed for its nonempty shape.
        assert_eq!(
            unsafe { super::cells::sparse_nonzero_count(arena, resolved) },
            3
        );
        let maximum =
            unsafe { super::cells::tensor_extremum(arena, resolved, 1, std::ptr::null()) };
        // SAFETY: the extremum optional belongs to the live arena.
        let maximum_bits = unsafe { faber_rt_clif::__faber_clif_v1_opt_bits(arena, maximum) };
        assert_eq!(f64::from_bits(maximum_bits as u64), 3.0);
        let destination = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                radix_mir_values::dense::DenseStorage::Values(vec![Value::Float(0.0); 3]),
                vec![3],
            )
            .expect("typed destination"),
        ));
        let dest = with_bridge(arena, |state| tensor_handle(state, &destination));
        unsafe { super::cells::tensor_copy_into(arena, dest, resolved) };
        assert_eq!(read(dest, 0), Some(Value::Float(2.0)));
        assert_eq!(read(dest, 1), Some(Value::Float(3.0)));
        assert_eq!(read(dest, 2), Some(Value::Float(-1.0)));
        // Self-copy remains a no-op.
        unsafe { super::cells::tensor_copy_into(arena, dest, dest) };
        assert_eq!(read(dest, 2), Some(Value::Float(-1.0)));

        // Row fill reads the custom view outside the bridge, for both copy and in-place forms.
        let row_target = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                radix_mir_values::dense::DenseStorage::Values(vec![Value::Float(0.0); 6]),
                vec![3, 2],
            )
            .expect("row target"),
        ));
        let row_handle = with_bridge(arena, |state| tensor_handle(state, &row_target));
        let copied = unsafe { super::cells::tensor_fill_row(arena, row_handle, resolved, 1) };
        for (index, expected) in [2.0, 2.0, 3.0, 3.0, -1.0, -1.0].into_iter().enumerate() {
            assert_eq!(read(copied, index), Some(Value::Float(expected)));
            assert_eq!(read(row_handle, index), Some(Value::Float(0.0)));
        }
        assert_eq!(
            unsafe { super::cells::tensor_fill_row(arena, row_handle, resolved, 0) },
            row_handle
        );
        for (index, expected) in [2.0, 2.0, 3.0, 3.0, -1.0, -1.0].into_iter().enumerate() {
            assert_eq!(read(row_handle, index), Some(Value::Float(expected)));
        }

        // Unary maps resolve lazy cells without holding the bridge across callbacks.
        let mapped = unsafe { super::lift::tensor_map(arena, resolved, 0, device::DENSE_KIND_F64) };
        for (index, expected) in [2.0, 3.0, 1.0].into_iter().enumerate() {
            assert_eq!(read(mapped, index), Some(Value::Float(expected)));
        }
        let relu = unsafe { super::lift::tensor_map(arena, resolved, 100, device::DENSE_KIND_F64) };
        for (index, expected) in [2.0, 3.0, 0.0].into_iter().enumerate() {
            assert_eq!(read(relu, index), Some(Value::Float(expected)));
        }

        // Narrowing a lazy integer view must not hold the bridge while remap reenters it.
        let integers = Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(
                radix_mir_values::dense::DenseStorage::Values(vec![
                    Value::Int(4),
                    Value::Int(5),
                    Value::Int(6),
                ]),
                vec![3],
            )
            .expect("integer tensor"),
        ));
        let integer_handle = with_bridge(arena, |state| tensor_handle(state, &integers));
        let offsets = faber_rt_clif::__faber_clif_v1_list_new(arena);
        unsafe { push_cell(arena, offsets, abi::TAG_INT as i32, 1) };
        let shifted_integer = unsafe { tensor_shift(arena, integer_handle, offsets) };
        let integer_view = unsafe {
            tensor_limes_custom(
                arena,
                shifted_integer,
                handle,
                remap as *const u8,
                std::ptr::null(),
            )
        };
        // Binary maps resolve both operands without holding the bridge across callbacks.
        let hypot = unsafe {
            super::lift::tensor_map2(arena, resolved, remap_only, 1, device::DENSE_KIND_F64)
        };
        for (index, expected) in [8.0_f64.sqrt(), 18.0_f64.sqrt(), 2.0_f64.sqrt()]
            .into_iter()
            .enumerate()
        {
            let Some(Value::Float(actual)) = read(hypot, index) else {
                panic!("hypot result is not a float");
            };
            assert!(actual.is_finite() && (actual - expected).abs() < 1e-12);
        }
        // Both the mantissa and exponent can be callback-backed views.
        let scaled = unsafe {
            super::lift::tensor_ldexp_tensor(
                arena,
                resolved,
                integer_view,
                0,
                device::DENSE_KIND_F64,
            )
        };
        for (index, expected) in [64.0, 192.0, -16.0].into_iter().enumerate() {
            assert_eq!(read(scaled, index), Some(Value::Float(expected)));
        }
        let scaled = unsafe {
            super::lift::tensor_ldexp_scalar(arena, resolved, 1, 0, device::DENSE_KIND_F64)
        };
        assert_eq!(read(scaled, 2), Some(Value::Float(-2.0)));
        let converted =
            unsafe { super::lift::tensor_map(arena, integer_view, 104, device::TENSOR_KIND_I8) };
        let narrowed = unsafe {
            super::lift::tensor_narrow_checked(arena, integer_view, device::TENSOR_KIND_I8)
        };
        for (index, expected) in [5, 6, 4].into_iter().enumerate() {
            assert_eq!(read(converted, index), Some(Value::Int(expected)));
            assert_eq!(read(narrowed, index), Some(Value::Int(expected)));
        }

        // Checked narrowing still reports a negative cell that cannot fit in u8.
        let rejected =
            unsafe { super::lift::tensor_narrow_checked(arena, resolved, device::DENSE_KIND_U8) };
        assert_eq!(rejected, 0);
        assert_ne!(unsafe { super::lift::tensor_narrow_failure(arena) }, 0);

        let suffix = b" overflow";
        let stored = unsafe {
            super::lift::tensor_store(
                arena,
                integer_view,
                device::TENSOR_KIND_I8,
                suffix.as_ptr(),
                suffix.len() as i64,
            )
        };
        assert_eq!(read(stored, 0), Some(Value::Int(5)));
        assert_eq!(read(stored, 1), Some(Value::Int(6)));
        assert_eq!(read(stored, 2), Some(Value::Int(4)));

        // A remap that leaves its axis is a policy-mapping failure, not an optional hole: the
        // bridge's read keeps the runner's identity for it.
        let shift_list = faber_rt_clif::__faber_clif_v1_list_new(arena);
        // SAFETY: fresh live list handle; the cell is in range.
        unsafe { push_cell(arena, shift_list, abi::TAG_INT as i32, 1) };
        // SAFETY: a second shifted view of the same source is live for this run.
        let refused_shift = unsafe { tensor_shift(arena, handle, shift_list) };
        // SAFETY: as above.
        let refused_view = unsafe {
            tensor_limes_custom(
                arena,
                refused_shift,
                0,
                refused as *const u8,
                std::ptr::null(),
            )
        };
        let error = with_bridge(arena, |state| {
            let tensor = lookup_tensor(arena, state, refused_view);
            let tensor = tensor.borrow();
            tensor
                .resolve_edge_coordinate(&[2])
                .expect_err("an out-of-bounds remap refuses the read")
        });
        let expected = custom_edge_error(
            CustomEdgeValueError::Policy(CustomEdgePolicyError::MappedCoordinateOutOfBounds),
            radix::module::lexer::Span::default(),
        );
        let actual = custom_edge_error(error, radix::module::lexer::Span::default());
        assert_eq!(actual.issue, expected.issue);
        assert_eq!(actual.code, expected.code);

        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    // SAFETY: entry obeys the runtime ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn custom_edge_matmul_roots_peer_during_callback_collection() {
    unsafe extern "C" fn remap(arena: *const Arena, _env: i64, _receiver: i64, _coord: i64) -> i64 {
        for _ in 0..256 {
            unsafe { super::cells::tensor_empty(arena) };
        }
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
        unsafe {
            push_cell(&*arena, list, abi::TAG_INT as i32, 0);
            push_cell(&*arena, list, abi::TAG_INT as i32, 0);
        }
        list as i64
    }
    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-edge-matmul-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let make = |values: [f64; 4]| {
            Rc::new(RefCell::new(
                TensorValue::try_contiguous_typed(
                    radix_mir_values::dense::DenseStorage::Values(
                        values.map(Value::Float).to_vec(),
                    ),
                    vec![2, 2],
                )
                .expect("matrix"),
            ))
        };
        let source = make([1.0, 2.0, 3.0, 4.0]);
        let peer = make([1.0, 0.0, 0.0, 1.0]);
        let handle = with_bridge(arena, |state| tensor_handle(state, &source));
        let peer = with_bridge(arena, |state| tensor_handle(state, &peer));
        let offsets = faber_rt_clif::__faber_clif_v1_list_new(arena);
        unsafe {
            push_cell(arena, offsets, abi::TAG_INT as i32, 0);
            push_cell(arena, offsets, abi::TAG_INT as i32, 1);
        }
        let shifted = unsafe { tensor_shift(arena, handle, offsets) };
        let view =
            unsafe { tensor_limes_custom(arena, shifted, 0, remap as *const u8, std::ptr::null()) };
        let before = with_bridge(arena, |state| state.tensors.stats().collections);
        let product =
            unsafe { super::lift::tensor_matmul(arena, view, peer, device::DENSE_KIND_F64) };
        let after = with_bridge(arena, |state| {
            assert_eq!(state.roots.words().count(), 0);
            state.tensors.stats().collections
        });
        assert!(after > before, "callback must collect while peer is rooted");
        let product = with_bridge(arena, |state| {
            lookup_tensor(arena, state, product).borrow().clone()
        });
        for (index, expected) in [2.0, 1.0, 4.0, 1.0].into_iter().enumerate() {
            assert_eq!(
                super::cells::bridge_read(arena, &product, index),
                Some(Value::Float(expected))
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn tensor_rows_roots_peers_during_custom_edge_collection() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    // Collections counter observed at the end of the first `remap` completion,
    // i.e. inside the callback window of `tensor_rows`.
    static CALLBACK_AFTER: AtomicU64 = AtomicU64::new(0);
    static CALLBACK_AFTER_SET: AtomicBool = AtomicBool::new(false);

    unsafe extern "C" fn remap(arena: *const Arena, _env: i64, _receiver: i64, _coord: i64) -> i64 {
        // Reenter enough times to force a collection after tensor_rows' initial collection.
        for _ in 0..256 {
            unsafe { super::cells::tensor_empty(arena) };
        }
        if !CALLBACK_AFTER_SET.swap(true, Ordering::Relaxed) {
            // SAFETY: generated code passes its live root arena.
            let collections = with_bridge(unsafe { &*arena }, |state| {
                state.tensors.stats().collections
            });
            CALLBACK_AFTER.store(collections, Ordering::Relaxed);
        }
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
        unsafe { push_cell(&*arena, list, abi::TAG_INT as i32, 0) };
        list as i64
    }

    unsafe fn run(pointer: *const std::ffi::c_void, custom_gamma: bool) -> i32 {
        let arena = unsafe { &*pointer.cast::<Arena>() };
        // Each variant (source and gamma) needs a fresh callback window.
        CALLBACK_AFTER.store(0, Ordering::Relaxed);
        CALLBACK_AFTER_SET.store(false, Ordering::Relaxed);
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-row-root-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let make = |values: [f64; 3]| {
            Rc::new(RefCell::new(
                TensorValue::try_contiguous_typed(
                    radix_mir_values::dense::DenseStorage::Values(
                        values.map(Value::Float).to_vec(),
                    ),
                    vec![3],
                )
                .expect("typed tensor"),
            ))
        };
        let source = make([1.0, 2.0, 3.0]);
        let gamma = make([1.0, 1.0, 1.0]);
        let beta = make([10.0, 20.0, 30.0]);
        let source_handle = with_bridge(arena, |state| tensor_handle(state, &source));
        let gamma_handle = with_bridge(arena, |state| tensor_handle(state, &gamma));
        let beta_handle = with_bridge(arena, |state| tensor_handle(state, &beta));
        let target = if custom_gamma {
            gamma_handle
        } else {
            source_handle
        };
        let shift = faber_rt_clif::__faber_clif_v1_list_new(arena);
        unsafe { push_cell(arena, shift, abi::TAG_INT as i32, 1) };
        let shifted = unsafe { tensor_shift(arena, target, shift) };
        let custom = unsafe {
            tensor_limes_custom(arena, shifted, target, remap as *const u8, std::ptr::null())
        };
        let (source_handle, gamma_handle) = if custom_gamma {
            (source_handle, custom)
        } else {
            (custom, gamma_handle)
        };
        let before = with_bridge(arena, |state| state.tensors.stats().collections);
        let result = unsafe {
            super::tensor_rows::tensor_rows(
                arena,
                source_handle,
                3,
                0,
                0.0,
                gamma_handle,
                beta_handle,
            )
        };
        let after = with_bridge(arena, |state| {
            assert_eq!(state.roots.words().count(), 0, "operand frame must close");
            state.tensors.stats().collections
        });
        assert!(
            CALLBACK_AFTER_SET.load(Ordering::Relaxed),
            "remap never ran"
        );
        let callback_after = CALLBACK_AFTER.load(Ordering::Relaxed);
        assert!(
            callback_after > before,
            "collection fired inside callback resolution"
        );
        assert!(after >= callback_after);
        assert!(after > before, "callback must trigger collection");
        let result = with_bridge(arena, |state| lookup_tensor(arena, state, result));
        let snapshot = result.borrow().clone();
        let expected = if custom_gamma {
            [10.0 - 1.5_f64.sqrt(), 20.0, 30.0 + 1.5_f64.sqrt()]
        } else {
            [10.0, 20.0 + 1.5_f64.sqrt(), 30.0 - 1.5_f64.sqrt()]
        };
        for (index, expected) in expected.into_iter().enumerate() {
            let Some(Value::Float(actual)) = super::cells::bridge_read(arena, &snapshot, index)
            else {
                panic!("missing result cell {index}");
            };
            assert!(
                (actual - expected).abs() < 1e-10,
                "cell {index}: {actual} != {expected}"
            );
        }
        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }
    unsafe extern "C" fn source_entry(pointer: *const std::ffi::c_void) -> i32 {
        unsafe { run(pointer, false) }
    }
    unsafe extern "C" fn gamma_entry(pointer: *const std::ffi::c_void) -> i32 {
        unsafe { run(pointer, true) }
    }
    assert_eq!(
        unsafe { faber_rt_clif::run_program(Vec::new(), source_entry) },
        0
    );
    assert_eq!(
        unsafe { faber_rt_clif::run_program(Vec::new(), gamma_entry) },
        0
    );
}

#[test]
fn tensor_shaped_compare_short_circuits_lazily_without_materializing_views() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static REMAP_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn remap_shift_4(
        arena: *const Arena,
        _env: i64,
        _receiver: i64,
        coord: i64,
    ) -> i64 {
        REMAP_CALLS.fetch_add(1, Ordering::Relaxed);
        let displaced = unsafe {
            faber_rt_clif::__faber_clif_v1_list_get(arena, coord as *const faber_rt_clif::List, 0)
        };
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena);
        unsafe { push_cell(&*arena, list, abi::TAG_INT as i32, displaced - 4) };
        list as i64
    }

    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-shaped-compare-lazy-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        let make_f64 = |values: &[f64]| {
            Rc::new(RefCell::new(
                TensorValue::try_contiguous_typed(
                    radix_mir_values::dense::DenseStorage::Values(
                        values.iter().copied().map(Value::Float).collect(),
                    ),
                    vec![i64::try_from(values.len()).expect("len fits i64")],
                )
                .expect("typed f64 tensor"),
            ))
        };
        let wrap_lazy = |values: &[f64]| {
            let base = make_f64(values);
            let handle = with_bridge(arena, |state| tensor_handle(state, &base));
            let shift = faber_rt_clif::__faber_clif_v1_list_new(arena);
            unsafe { push_cell(arena, shift, abi::TAG_INT as i32, 4) };
            let shifted = unsafe { tensor_shift(arena, handle, shift) };
            unsafe {
                tensor_limes_custom(
                    arena,
                    shifted,
                    0,
                    remap_shift_4 as *const u8,
                    std::ptr::null(),
                )
            }
        };

        let left_fail_0 = wrap_lazy(&[10.0, 1.0, 2.0, 3.0]);
        let right_dense = with_bridge(arena, |state| {
            tensor_handle(state, &make_f64(&[5.0, 2.0, 3.0, 4.0]))
        });
        let left_nan_1 = wrap_lazy(&[1.0, f64::NAN, 2.0, 3.0]);
        let right_five = with_bridge(arena, |state| {
            tensor_handle(state, &make_f64(&[5.0, 5.0, 5.0, 5.0]))
        });
        let empty = with_bridge(arena, |state| tensor_handle(state, &make_f64(&[])));
        let u64_high = with_bridge(arena, |state| {
            let tensor = Rc::new(RefCell::new(
                TensorValue::try_contiguous_typed(
                    radix_mir_values::dense::DenseStorage::Values(vec![
                        Value::UInt(u64::MAX - 1),
                        Value::UInt(u64::MAX),
                    ]),
                    vec![2],
                )
                .expect("typed u64 tensor"),
            ));
            tensor_handle(state, &tensor)
        });

        let handles_before = with_bridge(arena, |state| state.tensors.stats().live);

        // Shapes: fails at index 0 -> must read ONLY index 0 (never materialize all 4 cells).
        REMAP_CALLS.store(0, Ordering::Relaxed);
        let res = unsafe {
            tensor_shaped_compare(
                arena,
                0, // Below
                abi::TAG_TENSOR as i32,
                left_fail_0,
                abi::TAG_TENSOR as i32,
                right_dense,
            )
        };
        assert_eq!(res, 0);
        assert_eq!(
            REMAP_CALLS.load(Ordering::Relaxed),
            1,
            "Shapes must short-circuit after element 0"
        );

        // Shapes with NaN at index 1: index 0 passes, index 1 fails -> reads only 2 cells.
        REMAP_CALLS.store(0, Ordering::Relaxed);
        let res = unsafe {
            tensor_shaped_compare(
                arena,
                0, // Below
                abi::TAG_TENSOR as i32,
                left_nan_1,
                abi::TAG_TENSOR as i32,
                right_five,
            )
        };
        assert_eq!(res, 0);
        assert_eq!(
            REMAP_CALLS.load(Ordering::Relaxed),
            2,
            "NaN at element 1 must short-circuit without touching tail"
        );

        // ShapeScalar: fails at index 0 -> reads ONLY index 0.
        REMAP_CALLS.store(0, Ordering::Relaxed);
        let res = unsafe {
            tensor_shaped_compare(
                arena,
                0, // Below
                abi::TAG_TENSOR as i32,
                left_fail_0,
                abi::TAG_FLOAT as i32,
                5.0_f64.to_bits().cast_signed(),
            )
        };
        assert_eq!(res, 0);
        assert_eq!(
            REMAP_CALLS.load(Ordering::Relaxed),
            1,
            "ShapeScalar must short-circuit after element 0"
        );

        // ScalarShape: fails at index 0 -> reads ONLY index 0.
        REMAP_CALLS.store(0, Ordering::Relaxed);
        let res = unsafe {
            tensor_shaped_compare(
                arena,
                2, // Above (5.0 > 10.0 is false)
                abi::TAG_FLOAT as i32,
                5.0_f64.to_bits().cast_signed(),
                abi::TAG_TENSOR as i32,
                left_fail_0,
            )
        };
        assert_eq!(res, 0);
        assert_eq!(
            REMAP_CALLS.load(Ordering::Relaxed),
            1,
            "ScalarShape must short-circuit after element 0"
        );

        // Empty tensor is vacuously true for all 4 ops, even with a NaN scalar.
        for op_code in 0..=3 {
            let res = unsafe {
                tensor_shaped_compare(
                    arena,
                    op_code,
                    abi::TAG_TENSOR as i32,
                    empty,
                    abi::TAG_FLOAT as i32,
                    f64::NAN.to_bits().cast_signed(),
                )
            };
            assert_eq!(res, 1, "empty tensor op {op_code} must be vacuously true");
        }

        // High-bit unsigned u64 comparison stays unsigned across the bridge.
        let res_above = unsafe {
            tensor_shaped_compare(
                arena,
                2, // Above
                abi::TAG_TENSOR as i32,
                u64_high,
                abi::TAG_U64 as i32,
                1,
            )
        };
        assert_eq!(res_above, 1);
        let res_below = unsafe {
            tensor_shaped_compare(
                arena,
                0, // Below
                abi::TAG_TENSOR as i32,
                u64_high,
                abi::TAG_U64 as i32,
                1,
            )
        };
        assert_eq!(res_below, 0);

        // Zero boolean mask tensors were allocated during any comparison.
        let handles_after = with_bridge(arena, |state| state.tensors.stats().live);
        assert_eq!(handles_after, handles_before);

        BRIDGE.with(|bridge| *bridge.borrow_mut() = None);
        0
    }

    // SAFETY: entry obeys the runtime ABI and does not retain its arena.
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}

#[test]
fn limes_edge_symbols_are_served_by_the_bridge() {
    let symbols = bridge_symbols();
    let mut names: Vec<&str> = symbols.iter().map(|(name, _)| *name).collect();
    names.sort_unstable();
    let unique = names.len();
    names.dedup();
    assert_eq!(names.len(), unique, "the JIT bridge registers a name twice");
    assert!(
        symbols.iter().all(|(_, pointer)| !pointer.is_null()),
        "the JIT bridge registers a null pointer"
    );
    for symbol in [device::TENSOR_LIMES_BUILTIN, device::TENSOR_LIMES_CUSTOM] {
        let entries: Vec<_> = symbols
            .iter()
            .filter(|(name, _)| *name == symbol.name)
            .collect();
        assert_eq!(entries.len(), 1, "{} is not served once", symbol.name);
        assert!(!entries[0].1.is_null());
    }
}

/// A record row's struct identity for `tensor_set` comes from the backing layout: a
/// custom-edge view over a record tensor must refuse the write through the interpreter's
/// own invalid-index trap without resolving the policy, whose remap would reenter the
/// borrowed bridge. Runs in a child because the refusal is a run-ending trap.
#[test]
fn record_set_on_a_custom_edge_view_refuses_without_resolving_the_policy() {
    const CHILD: &str = "FABER_EDGE_RECORD_SET_VIEW";
    if std::env::var(CHILD).is_ok() {
        run_record_set_view_child();
        panic!("a tensor_set on a custom edge view must trap");
    }
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            &format!(
                "{}::record_set_on_a_custom_edge_view_refuses_without_resolving_the_policy",
                module_path!().split_once("::").expect("crate module").1
            ),
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .expect("run record set child");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success(),
        "the set must end the run: {stderr}"
    );
    assert!(
        !stderr.contains("panicked"),
        "the set must refuse from the backing layout, not resolve the policy: {stderr}"
    );
    assert_eq!(
        stderr.lines().collect::<Vec<_>>(),
        vec!["error: tensor set invalid index"],
        "the interpreter's invalid-index trap: {stderr:?}"
    );
}

/// Build a two-row record tensor, resolve a custom edge policy over a shifted view, and
/// `tensor_set` one row through the view. The policy's remap panics: the set must take the
/// row identity from the backing layout and never call it, so the run ends in the trap.
fn run_record_set_view_child() {
    use radix::module::lexer::{Interner, Span};
    use radix_mir::{MirValidationContext, ValidatedMir};
    use radix_types::{IndexExpr, NumericWidth};

    unsafe extern "C" fn remap(
        _arena: *const Arena,
        _env: i64,
        _receiver: i64,
        _coord: i64,
    ) -> i64 {
        panic!("a tensor_set must not resolve the custom edge policy");
    }

    unsafe extern "C" fn entry(pointer: *const std::ffi::c_void) -> i32 {
        // SAFETY: run_program supplies its live root arena.
        let arena = unsafe { &*pointer.cast::<Arena>() };
        let mut types = radix_types::TypeTable::new();
        let integer16 = types.sized_numeric(radix_types::Primitive::Int, NumericWidth::I16);
        let integer8 = types.sized_numeric(radix_types::Primitive::Int, NumericWidth::I8);
        let four = types.intern_index(IndexExpr::Literal(4));
        let array = types.bounded_array(integer8, four);
        let def = radix_types::DefId(9813);
        let record_ty = types.intern(radix_types::Type::Struct(def));
        let two = types.intern_index(IndexExpr::Literal(2));
        let tensor_type = types.intern(radix_types::Type::Tensor(record_ty, two));
        let void = types.primitive(radix_types::Primitive::Void);
        let mut interner = Interner::new();
        let n = interner.intern("n");
        let values = interner.intern("values");
        let mut context = MirValidationContext::new(&types);
        context.struct_fields.insert(
            def,
            handroll::FxHashMap::from_iter([
                (n, radix_mir::MirType::semantic(integer16)),
                (values, radix_mir::MirType::semantic(array)),
            ]),
        );
        context.struct_field_order.insert(def, vec![n, values]);
        let program = radix_mir::MirProgram {
            functions: vec![radix_mir::MirFunction {
                id: radix_mir::MirFunctionId(0),
                source: None,
                name: None,
                params: vec![radix_mir::MirParam {
                    local: radix_mir::MirLocalId(0),
                    name: None,
                    ty: radix_mir::MirType::semantic(tensor_type),
                    mode: radix_mir::MirParamMode::Owned,
                    span: Span::default(),
                }],
                locals: vec![],
                temps: vec![],
                blocks: vec![radix_mir::MirBlock {
                    id: radix_mir::MirBlockId(0),
                    statements: vec![],
                    terminator: radix_mir::MirTerminator {
                        kind: radix_mir::MirTerminatorKind::Return(None),
                        span: Span::default(),
                    },
                    span: Span::default(),
                }],
                return_ty: radix_mir::MirType::semantic(void),
                error_ty: None,
                is_async: false,
                is_generator: false,
                shader_stage: None,
                span: Span::default(),
            }],
        };
        let validated = ValidatedMir::new(program, context).expect("valid record tensor MIR");
        let (record_layouts, record_cells) = record_tensor_specs(&validated, &interner);
        install_host_tensors(
            Vec::new(),
            PathBuf::from("tensor-edge-record-set-test"),
            FailureRendering {
                mode: radix::services::DiagnosticMode::Normal,
                pack: None,
            },
        );
        BRIDGE.with(|bridge| {
            let mut bridge = bridge.borrow_mut();
            let state = bridge.as_mut().expect("bridge installed");
            state.value_specs.record_layouts = record_layouts;
            state.value_specs.record_cells = record_cells;
        });

        let bytes = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let shape = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let row0 = faber_rt_clif::__faber_clif_v1_list_new(arena);
        let row1 = faber_rt_clif::__faber_clif_v1_list_new(arena);
        unsafe {
            for byte in [1, 0, 1, 2, 3, 4, 5, 0, 5, 6, 7, 8] {
                push_cell(arena, bytes, abi::TAG_INT as i32, i64::from(byte));
            }
            push_cell(arena, shape, abi::TAG_INT as i32, 2);
            push_cell(arena, row0, abi::TAG_INT as i32, 0);
            push_cell(arena, row1, abi::TAG_INT as i32, 1);
            let tensor = tensor_from_record_bytes(arena, bytes, shape, i64::from(record_ty.0));
            assert_ne!(tensor, 0);
            let shift_list = faber_rt_clif::__faber_clif_v1_list_new(arena);
            push_cell(arena, shift_list, abi::TAG_INT as i32, 1);
            let shifted = tensor_shift(arena, tensor, shift_list);
            let resolved =
                tensor_limes_custom(arena, shifted, tensor, remap as *const u8, std::ptr::null());
            // A row the source still owns: getting it touches no edge view.
            let record = tensor_get(arena, tensor, row1);
            // The set itself must refuse from the backing layout without resolving the policy.
            tensor_set(arena, resolved, row0, abi::TAG_STRUCT as i32, record);
            panic!("the set must trap on a custom edge view");
        }
    }
    assert_eq!(unsafe { faber_rt_clif::run_program(Vec::new(), entry) }, 0);
}
