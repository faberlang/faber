//! Host tensor top-k selection ABI entry point for `runtime/clif`.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "exact bit-reinterpretation of dense raw tensor cells"
)]

use radix_runtime_contract::tensor_topk::{
    TopkKey, compute_ordering_layout, ordering_selection_from_abi, select_topk_indices,
};
use radix_runtime_contract::trap::TrapKind;

use crate::tensor::{DenseKind, TAG_TENSOR, host, row_register};
use crate::{Arena, List, exit_trap, list_new_from};

fn raw_to_topk_key(kind: DenseKind, raw: u64) -> TopkKey {
    match kind {
        DenseKind::F32 => TopkKey::F32(f32::from_bits(raw as u32)),
        DenseKind::F64 => TopkKey::F64(f64::from_bits(raw)),
        DenseKind::I32 => TopkKey::I64(i64::from(raw as i32)),
        DenseKind::I64 => TopkKey::I64(raw as i64),
        DenseKind::U8 => TopkKey::U64(u64::from(raw as u8)),
        DenseKind::U32 => TopkKey::U64(u64::from(raw as u32)),
        DenseKind::U64 => TopkKey::U64(raw),
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64 => {
            exit_trap(
                "tensor topk requires an ordered numeric element type",
                TrapKind::ProgramLogic,
            )
        }
    }
}

/// Select top-k values and `u32` axis-local indices along one tensor axis:
/// `(handle, k, axis, descending) -> tuple [values_tensor, indices_tensor]`.
///
/// # Safety
/// `arena` is the live root arena and `handle` names a live dense tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_topk(
    arena: *const Arena,
    handle: i64,
    k: i64,
    axis: i64,
    descending: i8,
) -> *mut List {
    let (kind, shape, alloc) = {
        let source = unsafe { host(arena) }.get(handle);
        if source.lanes.is_some() {
            exit_trap("tensor topk layout is invalid", TrapKind::ProgramLogic);
        }
        (
            source.kind(),
            source.shape.iter().copied().collect::<Vec<_>>(),
            source.allocator(),
        )
    };
    if matches!(
        kind,
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64
    ) {
        exit_trap(
            "tensor topk requires an ordered numeric element type",
            TrapKind::ProgramLogic,
        );
    }
    let layout = compute_ordering_layout(&shape, ordering_selection_from_abi(k), axis)
        .unwrap_or_else(|err| exit_trap(err.message(), TrapKind::ProgramLogic));

    let (values_cells, indices_cells) = if layout.k == 0 || layout.output_len == 0 {
        (Vec::new(), Vec::new())
    } else {
        let source_raw = unsafe { host(arena) }.get(handle).logical_raw_vec();
        if source_raw.len() != layout.input_len {
            exit_trap("tensor topk layout is invalid", TrapKind::ProgramLogic);
        }
        let selected = select_topk_indices(&layout, descending != 0, |off| {
            raw_to_topk_key(kind, source_raw[off])
        });
        let mut values_cells = Vec::with_capacity(selected.len());
        let mut indices_cells = Vec::with_capacity(selected.len());
        for (src_off, axis_idx) in selected {
            values_cells.push(source_raw[src_off]);
            indices_cells.push(u64::from(axis_idx));
        }
        (values_cells, indices_cells)
    };

    let values_handle = row_register(
        arena,
        alloc,
        kind,
        &layout.output_shape,
        values_cells,
        &[handle],
    );
    let indices_handle = row_register(
        arena,
        alloc,
        DenseKind::U32,
        &layout.output_shape,
        indices_cells,
        &[handle, values_handle],
    );
    // Both handles escape inside a runtime tuple aggregate (not scanned by root frames).
    let host_ref = unsafe { host(arena) };
    if !host_ref.pin(values_handle) || !host_ref.pin(indices_handle) {
        exit_trap("tensor topk handle pin failed", TrapKind::ProgramLogic);
    }

    list_new_from(
        arena,
        &[(TAG_TENSOR, values_handle), (TAG_TENSOR, indices_handle)],
    )
}
