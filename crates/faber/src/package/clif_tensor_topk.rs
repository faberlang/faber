//! Host JIT bridge implementation for `MirCollectionOp::TensorTopk`.

use radix_mir_clif::abi;
use radix_runtime_contract::tensor_topk::{
    TopkKey, compute_ordering_layout, ordering_selection_from_abi, select_topk_indices,
};

use super::{
    Arena, DenseKind, Span, Value, collect_if_due, lookup_tensor, push_cell, tensor_handle,
    tensor_value_kind, trap, with_bridge,
};

fn value_to_topk_key(arena: &Arena, source_kind: Option<DenseKind>, value: &Value) -> TopkKey {
    match (source_kind, value) {
        (Some(DenseKind::F32), Value::Float(v)) =>
        {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "DenseKind::F32 cells store widened binary32 values"
            )]
            TopkKey::F32(*v as f32)
        }
        (_, Value::Float(v)) => TopkKey::F64(*v),
        (_, Value::Int(v)) => TopkKey::I64(*v),
        (_, Value::UInt(v)) => TopkKey::U64(*v),
        _ => trap(arena, "tensor topk element type mismatch"),
    }
}

/// Select top-k values and `u32` axis-local indices along one tensor axis:
/// `(handle, k, axis, descending) -> tuple [values_tensor, indices_tensor]`.
///
/// # Safety
/// `arena` is live and `handle` names a live tensor in the installed device bridge.
pub(super) unsafe extern "C" fn tensor_topk(
    arena: *const Arena,
    handle: i64,
    k: i64,
    axis: i64,
    descending: i8,
) -> *mut faber_rt_clif::List {
    // SAFETY: the generated caller supplies its live root arena.
    let arena = unsafe { &*arena };
    let source = with_bridge(arena, |state| {
        collect_if_due(arena, state, &[handle]);
        lookup_tensor(arena, state, handle).borrow().clone()
    });
    let shape = source.shape.clone();
    let source_kind: Option<DenseKind> = source.data.kind();
    if source_kind == Some(DenseKind::Bool) {
        trap(
            arena,
            "tensor topk requires an ordered numeric element type",
        );
    }
    let layout = compute_ordering_layout(&shape, ordering_selection_from_abi(k), axis)
        .unwrap_or_else(|err| trap(arena, err.message()));

    let (selected_values, selected_indices) = if layout.k == 0 || layout.output_len == 0 {
        (Vec::new(), Vec::new())
    } else {
        let logical =
            super::views::view_logical_values(arena, &source, "tensor topk layout is invalid");
        if logical.len() != layout.input_len {
            trap(arena, "tensor topk layout is invalid");
        }
        let selected = select_topk_indices(&layout, descending != 0, |off| {
            value_to_topk_key(arena, source_kind, &logical[off])
        });
        let mut vals = Vec::with_capacity(selected.len());
        let mut idxs = Vec::with_capacity(selected.len());
        for (src_off, axis_idx) in selected {
            vals.push(logical[src_off].clone());
            idxs.push(Value::UInt(u64::from(axis_idx)));
        }
        (vals, idxs)
    };

    let values_tensor = match tensor_value_kind(
        selected_values,
        source_kind,
        layout.output_shape.clone(),
        Span::default(),
    ) {
        Ok(Value::Tensor(tensor)) => tensor,
        Ok(_) => trap(arena, "tensor topk values carrier"),
        Err(error) => trap(arena, &error.message),
    };
    let indices_tensor = match tensor_value_kind(
        selected_indices,
        Some(DenseKind::U32),
        layout.output_shape,
        Span::default(),
    ) {
        Ok(Value::Tensor(tensor)) => tensor,
        Ok(_) => trap(arena, "tensor topk indices carrier"),
        Err(error) => trap(arena, &error.message),
    };

    with_bridge(arena, |state| {
        let values_handle = tensor_handle(state, &values_tensor);
        let indices_handle = tensor_handle(state, &indices_tensor);
        if !state.tensors.pin(values_handle) || !state.tensors.pin(indices_handle) {
            trap(arena, "tensor topk handle pin failed");
        }
        let tuple = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        #[expect(clippy::cast_possible_truncation, reason = "ABI tags fit in i32")]
        let tensor_tag = abi::TAG_TENSOR as i32;
        // SAFETY: `tuple` is a freshly allocated live list handle in `arena`.
        unsafe {
            push_cell(arena, tuple, tensor_tag, values_handle);
            push_cell(arena, tuple, tensor_tag, indices_handle);
        }
        tuple
    })
}
