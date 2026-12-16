//! Fused host block-scaled contraction ABI entry point for `runtime/clif`.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    reason = "semantic numeric conversions between raw tensor cell carriers and host float accumulators"
)]

use std::collections::HashMap;

use radix_runtime_contract::scaled_contraction::{
    ERR_SCALED_CONTRACTION_ELEMENT_TYPE, ERR_SCALED_CONTRACTION_ORIENTATION, ScaledContractionPlan,
    ScaledFloatPrecision, ScaledOrientationCode, execute_scaled_contraction_into,
};
use radix_runtime_contract::trap::TrapKind;

use crate::arena_region::collect;
use crate::tensor::{Cells, DenseKind, Tensor, TensorSlot, allocator, host, register};
use crate::{Arena, exit_trap};

fn dense_strided_index(tensor: &Tensor, row: usize, col: usize) -> Option<usize> {
    let idx = match tensor.shape.len() {
        1 => tensor
            .offset
            .checked_add(isize::try_from(row).ok()?.checked_mul(tensor.strides[0])?)?,
        2 => tensor
            .offset
            .checked_add(isize::try_from(row).ok()?.checked_mul(tensor.strides[0])?)?
            .checked_add(isize::try_from(col).ok()?.checked_mul(tensor.strides[1])?)?,
        _ => return None,
    };
    usize::try_from(idx).ok()
}

fn read_dense_numeric(cells: &Cells, idx: usize) -> Option<f64> {
    match cells {
        Cells::F32(values, _) => values.get(idx).map(|&value| f64::from(value)),
        Cells::F64(values, _) => values.get(idx).copied(),
        Cells::I32(values, _) => values.get(idx).map(|&value| f64::from(value)),
        Cells::I64(values, _) => values.get(idx).map(|&value| value as f64),
        Cells::U8(values, _) => values.get(idx).map(|&value| f64::from(value)),
        Cells::U32(values, _) => values.get(idx).map(|&value| f64::from(value)),
        Cells::U64(values) => values.get(idx).map(|&value| value as f64),
        Cells::Bool(..) | Cells::Raw(..) => None,
    }
}

fn read_dense_float(cells: &Cells, idx: usize) -> Option<f64> {
    match cells {
        Cells::F32(values, _) => values.get(idx).map(|&value| f64::from(value)),
        Cells::F64(values, _) => values.get(idx).copied(),
        _ => None,
    }
}

/// Fused host block-scaled contraction:
/// `(peer, weights, scales, biases, orientation, groups, expected_group_width, result_kind) -> handle`.
///
/// Converts, scales, and optionally biases each physical weight element inside the
/// contraction loop without materializing an intermediate `[N, K]` float buffer.
/// Absent bias is represented by `biases == 0`.
///
/// # Safety
///
/// `arena` is the run's live root arena; `peer`, `weights`, `scales`, and nonzero
/// `biases` name live registry tensors.
#[unsafe(no_mangle)]
#[expect(
    clippy::too_many_arguments,
    reason = "C ABI entry point carrying canonical tensor handles and validated contraction metadata"
)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_scaled_contraction(
    arena: *const Arena,
    peer: i64,
    weights: i64,
    scales: i64,
    biases: i64,
    orientation: i64,
    groups: i64,
    expected_group_width: i64,
    result_kind: i64,
) -> i64 {
    let orientation = ScaledOrientationCode::from_i64(orientation)
        .unwrap_or_else(|| exit_trap(ERR_SCALED_CONTRACTION_ORIENTATION, TrapKind::ProgramLogic));
    let (dense_result_kind, precision) = match result_kind {
        0 => (DenseKind::F32, ScaledFloatPrecision::F32),
        1 => (DenseKind::F64, ScaledFloatPrecision::F64),
        _ => exit_trap(ERR_SCALED_CONTRACTION_ELEMENT_TYPE, TrapKind::ProgramLogic),
    };
    let alloc = unsafe { allocator(arena) };
    let (shape, cells) = {
        // SAFETY: live arena; operand handles name registry tensors.
        let host = unsafe { host(arena) };
        let peer_tensor = host.get(peer);
        let weights_slot = host.slot(weights);
        let scales_tensor = host.get(scales);
        let biases_tensor = (biases != 0).then(|| host.get(biases));

        if peer_tensor.lanes.is_some()
            || scales_tensor.lanes.is_some()
            || !DenseKind::is_float(peer_tensor.kind())
            || !DenseKind::is_float(scales_tensor.kind())
        {
            exit_trap(ERR_SCALED_CONTRACTION_ELEMENT_TYPE, TrapKind::ProgramLogic);
        }
        if let Some(bias) = biases_tensor
            && (bias.lanes.is_some() || !DenseKind::is_float(bias.kind()))
        {
            exit_trap(ERR_SCALED_CONTRACTION_ELEMENT_TYPE, TrapKind::ProgramLogic);
        }
        if let TensorSlot::Dense(weight_dense) = weights_slot
            && (weight_dense.lanes.is_some() || weight_dense.kind() == DenseKind::Bool)
        {
            exit_trap(ERR_SCALED_CONTRACTION_ELEMENT_TYPE, TrapKind::ProgramLogic);
        }

        let plan = ScaledContractionPlan::validate(
            orientation,
            weights_slot.shape(),
            &scales_tensor.shape,
            biases_tensor.map(|bias| &bias.shape[..]),
            &peer_tensor.shape,
            groups,
            expected_group_width,
        )
        .unwrap_or_else(|err| exit_trap(err, TrapKind::ProgramLogic));

        let mut out = vec![0.0_f64; plan.out_len];
        let peer_cells = peer_tensor.cells.borrow();
        let scales_cells = scales_tensor.cells.borrow();
        let biases_cells = biases_tensor.map(|bias| bias.cells.borrow());
        let bias_reader = biases_tensor.zip(biases_cells.as_ref()).map(|(bt, bc)| {
            move |n: usize, g: usize| {
                let idx = dense_strided_index(bt, n, g)?;
                read_dense_float(bc, idx)
            }
        });
        let read_scale = |n: usize, g: usize| {
            let idx = dense_strided_index(scales_tensor, n, g)?;
            read_dense_float(&scales_cells, idx)
        };
        let read_peer = |row: usize, col: usize| {
            let idx = dense_strided_index(peer_tensor, row, col)?;
            read_dense_float(&peer_cells, idx)
        };

        let status = match weights_slot {
            TensorSlot::Dense(weight_dense) => {
                let weight_cells = weight_dense.cells.borrow();
                execute_scaled_contraction_into(
                    &plan,
                    precision,
                    &mut out,
                    |n, k| {
                        let idx = dense_strided_index(weight_dense, n, k)?;
                        read_dense_numeric(&weight_cells, idx)
                    },
                    read_scale,
                    bias_reader,
                    read_peer,
                )
            }
            TensorSlot::Packed(packed) => {
                let k_dim = plan.cols;
                let signed = packed.storage.signed;
                execute_scaled_contraction_into(
                    &plan,
                    precision,
                    &mut out,
                    |n, k| {
                        let linear = n.checked_mul(k_dim)?.checked_add(k)?;
                        let raw = packed.get(linear)?;
                        Some(if signed {
                            raw as f64
                        } else {
                            (raw as u64) as f64
                        })
                    },
                    read_scale,
                    bias_reader,
                    read_peer,
                )
            }
        };
        if let Err(err) = status {
            exit_trap(err, TrapKind::ProgramLogic);
        }

        let cells = match dense_result_kind {
            DenseKind::F32 => {
                let values = collect(alloc, out.iter().map(|&value| value as f32));
                Cells::F32(values, HashMap::new())
            }
            DenseKind::F64 => {
                let values = collect(alloc, out.iter().copied());
                Cells::F64(values, HashMap::new())
            }
            _ => exit_trap(ERR_SCALED_CONTRACTION_ELEMENT_TYPE, TrapKind::ProgramLogic),
        };
        let shape = collect(alloc, plan.output_shape().into_iter());
        (shape, cells)
    };
    let mut roots = [peer, weights, scales, biases];
    let extra_roots = if biases != 0 {
        &roots[..]
    } else {
        roots[3] = 0;
        &roots[..3]
    };
    // SAFETY: live arena; all operand handles are rooted across collection.
    unsafe {
        register(
            arena,
            Tensor::contiguous(alloc, shape, cells, None),
            extra_roots,
        )
    }
}

#[cfg(test)]
#[path = "tensor_scaled_contraction_test.rs"]
mod scaled_contraction_test;
