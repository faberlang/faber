//! Host archive entry point for routed expert contractions.
use crate::arena_region::collect;
use crate::tensor::{Cells, DenseKind, Tensor, allocator, host, register};
use crate::{Arena, exit_trap};
use radix_runtime_contract::routed_contraction::{
    RoutedPlan, execute_routed_contraction_f32_into, execute_routed_contraction_into,
};
use radix_runtime_contract::trap::TrapKind;
use std::collections::HashMap;

fn offset(tensor: &Tensor, mut linear: usize) -> Option<usize> {
    let mut offset = tensor.offset;
    for axis in (0..tensor.shape.len()).rev() {
        let extent = usize::try_from(tensor.shape[axis]).ok()?;
        if extent == 0 {
            return None;
        }
        let coordinate = isize::try_from(linear % extent).ok()?;
        linear /= extent;
        offset = offset.checked_add(coordinate.checked_mul(tensor.strides[axis])?)?;
    }
    if linear != 0 {
        return None;
    }
    usize::try_from(offset).ok()
}

fn read_float(tensor: &Tensor, cells: &Cells, i: usize) -> Option<f64> {
    let i = offset(tensor, i)?;
    match cells {
        Cells::F32(values, _) => values.get(i).map(|v| f64::from(*v)),
        Cells::F64(values, _) => values.get(i).copied(),
        _ => None,
    }
}

/// Evaluate runtime tensor handles in canonical bank, ids, gates, x order.
///
/// # Safety
/// `arena` is live and the four handles name live tensors in its registry.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_routed_contraction(
    arena: *const Arena,
    bank: i64,
    ids: i64,
    gates: i64,
    x: i64,
    kind: i64,
) -> i64 {
    let result_kind = match kind {
        0 => DenseKind::F32,
        1 => DenseKind::F64,
        _ => exit_trap("routed contraction element type", TrapKind::ProgramLogic),
    };
    // SAFETY: the caller supplies the live root arena and registered handles.
    let alloc = unsafe { allocator(arena) };
    let (shape, cells) = {
        // SAFETY: the arena and handles are live for the call.
        let host = unsafe { host(arena) };
        let bank = host.get(bank);
        let ids = host.get(ids);
        let gates = host.get(gates);
        let x = host.get(x);
        if [bank, gates, x]
            .iter()
            .any(|t| t.lanes.is_some() || t.kind() != result_kind)
            || ids.lanes.is_some()
            || !matches!(ids.kind(), DenseKind::I32 | DenseKind::U32)
        {
            exit_trap("routed contraction element type", TrapKind::ProgramLogic);
        }
        let plan = RoutedPlan::validate(&bank.shape, &ids.shape, &gates.shape, &x.shape)
            .unwrap_or_else(|err| exit_trap(err, TrapKind::ProgramLogic));
        let bank_cells = bank.cells.borrow();
        let id_cells = ids.cells.borrow();
        let gate_cells = gates.cells.borrow();
        let x_cells = x.cells.borrow();
        let read_id = |i| {
            let i = offset(ids, i)?;
            match &*id_cells {
                Cells::I32(values, _) => values.get(i).map(|v| i64::from(*v)),
                Cells::U32(values, _) => values.get(i).map(|v| i64::from(*v)),
                _ => None,
            }
        };
        let cells = match result_kind {
            DenseKind::F32 => {
                let mut output = vec![0.0_f32; plan.tokens * plan.outputs];
                execute_routed_contraction_f32_into(
                    &plan,
                    &mut output,
                    |i| read_float(bank, &bank_cells, i).map(|v| v as f32),
                    read_id,
                    |i| read_float(gates, &gate_cells, i).map(|v| v as f32),
                    |i| read_float(x, &x_cells, i).map(|v| v as f32),
                )
                .unwrap_or_else(|err| exit_trap(err, TrapKind::ProgramLogic));
                Cells::F32(collect(alloc, output.into_iter()), HashMap::new())
            }
            DenseKind::F64 => {
                let mut output = vec![0.0_f64; plan.tokens * plan.outputs];
                execute_routed_contraction_into(
                    &plan,
                    &mut output,
                    |i| read_float(bank, &bank_cells, i),
                    read_id,
                    |i| read_float(gates, &gate_cells, i),
                    |i| read_float(x, &x_cells, i),
                )
                .unwrap_or_else(|err| exit_trap(err, TrapKind::ProgramLogic));
                Cells::F64(collect(alloc, output.into_iter()), HashMap::new())
            }
            _ => exit_trap("routed contraction element type", TrapKind::ProgramLogic),
        };
        (
            collect(alloc, [ids.shape[0], bank.shape[1]].into_iter()),
            cells,
        )
    };
    // SAFETY: the arena is live and operand handles are roots during registration.
    unsafe {
        register(
            arena,
            Tensor::contiguous(alloc, shape, cells, None),
            &[bank, ids, gates, x],
        )
    }
}

#[cfg(test)]
#[path = "tensor_routed_test.rs"]
mod tests;
