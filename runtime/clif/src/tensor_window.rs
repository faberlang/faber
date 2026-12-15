use super::*;

/// Copy a tensor's cells into a contiguous leading-axis window of another's existing
/// storage: (base, leading index, leading extent, source) -> void. The window starts at
/// the flat row-major offset of `leading index` and spans `leading_extent` rows; a window
/// outside the base, or a source longer than the window's own `extent × stride` cells,
/// ends the run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_slice_view_copy_into(
    arena: *const Arena,
    base: i64,
    leading_index: i64,
    leading_extent: i64,
    source: i64,
) {
    let (source_len, source_cells, source_lanes) = {
        // SAFETY: live arena; both handles name registry tensors.
        let host = unsafe { host(arena) };
        let source = host.get(source);
        let alloc = source.allocator();
        let lanes = source.lanes.as_ref().map(|lanes| {
            let lanes = lanes.borrow();
            let len = source.logical_len();
            (0..len)
                .map(|logical| {
                    let physical = source.physical_offset(logical).unwrap_or_else(|| {
                        exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic)
                    });
                    lanes[physical].to_vec()
                })
                .collect::<Vec<_>>()
        });
        (
            source.logical_len(),
            if lanes.is_some() {
                Cells::new(DenseKind::F64, alloc, 0)
            } else {
                source.materialize_cells(alloc)
            },
            lanes,
        )
    };
    // SAFETY: live arena; the base names a registry tensor.
    let base = unsafe { host(arena) }.get(base);
    let (offset, _) =
        tensor_window_offset_and_capacity(&clone_copy(&base.shape), leading_index, leading_extent)
            .filter(|&(_, capacity)| source_len <= capacity)
            .unwrap_or_else(|| exit_trap(ERR_SECTIO_WINDOW_BOUNDS, TrapKind::ProgramLogic));
    let base_contiguous = base.is_contiguous();
    let base_backing_len = base.backing_len();
    let physical = |logical: usize| {
        if base_contiguous {
            logical
        } else {
            base.physical_offset_in_backing(logical, base_backing_len)
                .unwrap_or_else(|| exit_trap(ERR_INDEX_OUT_OF_BOUNDS, TrapKind::ProgramLogic))
        }
    };
    match (base.lanes.as_ref(), source_lanes) {
        (Some(slots), Some(source)) => {
            let mut slots = slots.borrow_mut();
            for (logical, lane) in source.into_iter().enumerate() {
                let slot = &mut slots[physical(offset + logical)];
                if slot.len() != lane.len() {
                    exit_trap(
                        trap_text::TENSOR_COPY_INTO_LANE_COUNT,
                        TrapKind::ProgramLogic,
                    );
                }
                slot.copy_from_slice(&lane);
            }
        }
        (None, None) => {
            let mut cells = base.cells.borrow_mut();
            for logical in 0..source_len {
                cells.set_raw(physical(offset + logical), source_cells.raw(logical));
            }
        }
        _ => exit_trap(
            trap_text::TENSOR_COPY_INTO_ELEMENT_KIND,
            TrapKind::ProgramLogic,
        ),
    }
}

#[cfg(test)]
#[path = "tensor_window_test.rs"]
mod tensor_window_test;
