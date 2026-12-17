//! Host tensor row-wise operations (`tensor_rows`) and row registration helpers for CLIF AOT.

use super::*;

/// The binary64 number a row operation reads from one cell: floats widen, signed
/// and unsigned integers convert, and a boolean has no number, as the JIT
/// bridge's `number` does (`crates/faber/src/package/clif_tensor_rows.rs`).
#[allow(clippy::cast_precision_loss)]
fn row_number(kind: DenseKind, raw: u64) -> f64 {
    match kind {
        DenseKind::F32 => f64::from(f32::from_bits(raw as u32)),
        DenseKind::F64 => f64::from_bits(raw),
        DenseKind::I32 => f64::from(i32::from_ne_bytes((raw as u32).to_ne_bytes())),
        DenseKind::I64 => raw as i64 as f64,
        DenseKind::U8 => f64::from(raw as u8),
        DenseKind::U32 => f64::from(raw as u32),
        DenseKind::U64 => raw as f64,
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64 => {
            exit_trap("tensor row element type mismatch", TrapKind::ProgramLogic)
        }
    }
}

#[allow(clippy::cast_precision_loss)]
pub(super) fn row_numbers_from_raw(kind: DenseKind, cells: &[u64]) -> Vec<f64> {
    match kind {
        DenseKind::F32 => cells
            .iter()
            .map(|&raw| f64::from(f32::from_bits(raw as u32)))
            .collect(),
        DenseKind::F64 => cells.iter().map(|&raw| f64::from_bits(raw)).collect(),
        DenseKind::I32 => cells
            .iter()
            .map(|&raw| f64::from(raw as u32 as i32))
            .collect(),
        DenseKind::I64 => cells.iter().map(|&raw| raw as i64 as f64).collect(),
        DenseKind::U8 => cells.iter().map(|&raw| f64::from(raw as u8)).collect(),
        DenseKind::U32 => cells.iter().map(|&raw| f64::from(raw as u32)).collect(),
        DenseKind::U64 => cells.iter().map(|&raw| raw as f64).collect(),
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64
            if cells.is_empty() =>
        {
            Vec::new()
        }
        DenseKind::Bool | DenseKind::Text | DenseKind::Opt | DenseKind::Cf32 | DenseKind::Cf64 => {
            exit_trap("tensor row element type mismatch", TrapKind::ProgramLogic)
        }
    }
}

/// Store one binary64 row result under the tensor's own float kind, exactly as
/// the bridge's typed storage does. An integer tensor has no float store: the
/// bridge keeps boxed float cells there, and this host ends the run with the
/// runtime's numeric-element text instead of silently narrowing.
#[allow(clippy::cast_precision_loss)]
fn row_store_float(kind: DenseKind, value: f64) -> u64 {
    match kind {
        DenseKind::F32 => u64::from((value as f32).to_bits()),
        DenseKind::F64 => value.to_bits(),
        _ => exit_trap(
            trap_text::TENSOR_NUMERIC_ELEMENT_TYPE_MISMATCH,
            TrapKind::ProgramLogic,
        ),
    }
}

/// The gather id one cell carries, or the not-numerus text the interpreter and
/// the bridge print (`Value` debug) for a cell that is not an integer.
fn row_id(kind: DenseKind, raw: u64) -> i64 {
    let not_numerus = || -> i64 {
        let value = match kind {
            DenseKind::F32 | DenseKind::F64 => format!("Float({:?}", row_number(kind, raw)),
            DenseKind::Bool => format!("Bool({}", raw == 1),
            DenseKind::U64 => format!("UInt({raw}"),
            _ => format!("Int({raw}"),
        };
        exit_trap(
            &trap_text::tensor_gather_non_integer(&format!("{value})")),
            TrapKind::ProgramLogic,
        )
    };
    match kind {
        DenseKind::I32 => i64::from(i32::from_ne_bytes((raw as u32).to_ne_bytes())),
        DenseKind::I64 => raw as i64,
        DenseKind::U8 => i64::from(raw as u8),
        DenseKind::U32 => i64::from(raw as u32),
        DenseKind::U64 => i64::try_from(raw).unwrap_or_else(|_| not_numerus()),
        DenseKind::F32
        | DenseKind::F64
        | DenseKind::Bool
        | DenseKind::Text
        | DenseKind::Opt
        | DenseKind::Cf32
        | DenseKind::Cf64 => not_numerus(),
    }
}

/// An owned snapshot of one row peer: shape and raw cells, read from the
/// registry before the result registration can collect.
struct RowPeer {
    shape: Vec<i64>,
    cells: Vec<u64>,
    kind: DenseKind,
}

/// Snapshot one peer tensor, ending the run with `why` when it has no dense
/// logical layout, as the bridge's `logical_values` failures do.
fn row_peer(arena: *const Arena, handle: i64, why: &str) -> RowPeer {
    let peer = unsafe { host(arena) }.get(handle);
    if peer.lanes.is_some() {
        exit_trap(why, TrapKind::ProgramLogic);
    }
    RowPeer {
        shape: peer.shape.iter().copied().collect(),
        cells: peer.logical_raw_vec(),
        kind: peer.kind(),
    }
}

/// The call's handles that must stay rooted across the result registration, as
/// the bridge publishes before its collecting calls.
fn row_roots(handle: i64, operation: i64, gamma: i64, beta: i64) -> Vec<i64> {
    let mut roots = match operation {
        2 | 3 => vec![handle, gamma, beta],
        4 | 6 | 7 | 8 => vec![handle, gamma],
        _ => vec![handle],
    };
    roots.retain(|root| *root != 0);
    roots
}

/// Register a row result of the given dense kind from owned raw cells.
pub(crate) fn row_register(
    arena: *const Arena,
    alloc: RegionAllocator,
    kind: DenseKind,
    shape: &[i64],
    cells: Vec<u64>,
    roots: &[i64],
) -> i64 {
    let tensor = Tensor::contiguous(
        alloc,
        collect(alloc, shape.iter().copied()),
        Cells::from_raw(kind, alloc, cells),
        None,
    );
    // SAFETY: live arena; the call's handles are extra roots for the collection.
    unsafe { register(arena, tensor, roots) }
}

/// Softmax one row in binary64, preserving the bridge's max-subtracted order.
fn row_softmax(row: &mut [f64]) {
    let maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for value in row.iter_mut() {
        let exp = (*value - maximum).exp();
        sum += exp;
        *value = exp;
    }
    for value in row {
        *value /= sum;
    }
}

/// The Euclidean norm of every logical cell in binary64, as its bits.
fn row_norm(cells: &[f64]) -> i64 {
    let mut sum = 0.0;
    for value in cells {
        sum += value * value;
    }
    i64::from_ne_bytes(sum.sqrt().to_bits().to_ne_bytes())
}

/// Copy the rows of a rank-two table named by a rank-one integer id tensor, in
/// id order, with the interpreter's gather failure texts.
#[allow(clippy::cast_precision_loss)]
fn row_gather(
    arena: *const Arena,
    alloc: RegionAllocator,
    kind: DenseKind,
    shape: &[i64],
    table: &[u64],
    ids: i64,
    handle: i64,
) -> i64 {
    if shape.len() != 2 {
        exit_trap(
            "tensor gather requires a rank-2 table receiver",
            TrapKind::ProgramLogic,
        );
    }
    let rows = shape[0];
    let columns = usize::try_from(shape[1]).unwrap_or(0);
    let peer = row_peer(arena, ids, "tensor gather ids layout is invalid");
    if peer.shape.len() != 1 {
        exit_trap(
            "tensor gather ids must be a rank-1 tensor",
            TrapKind::ProgramLogic,
        );
    }
    let mut output: Vec<u64> = Vec::with_capacity(peer.cells.len() * columns);
    for raw in &peer.cells {
        let id = row_id(peer.kind, *raw);
        let row = usize::try_from(id)
            .ok()
            .filter(|_| id < rows)
            .unwrap_or_else(|| {
                exit_trap(
                    &format!("tensor gather id {id} is out of range for table rows {rows}"),
                    TrapKind::ProgramLogic,
                )
            });
        output.extend_from_slice(&table[row * columns..(row + 1) * columns]);
    }
    let count = i64::try_from(peer.cells.len())
        .unwrap_or_else(|_| exit_trap("tensor gather overflow", TrapKind::ProgramLogic));
    row_register(
        arena,
        alloc,
        kind,
        &[count, shape[1]],
        output,
        &[handle, ids],
    )
}

/// Rotate the leading `dim` cells of every row by the angles a
/// `[batch, dim / 2, 3]` table stores as (angle, cosine, sine). Consecutive
/// pairs rotate for the norm form, half-split pairs for the half form.
// WHY: arena, region, kind, shape, cells, form, dim, table and handle arrive
// as the dispatcher's explicit slots, as in every row operation here.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
fn row_rope(
    arena: *const Arena,
    alloc: RegionAllocator,
    kind: DenseKind,
    shape: &[i64],
    cells: &[u64],
    half_split: bool,
    dim: i64,
    table: i64,
    handle: i64,
) -> i64 {
    if shape.is_empty() || shape.len() > 2 {
        exit_trap("tensor rope requires rank 1 or 2", TrapKind::ProgramLogic);
    }
    let last = usize::try_from(shape[shape.len() - 1]).unwrap_or(0);
    let Some(width) = usize::try_from(dim)
        .ok()
        .filter(|width| *width > 0 && width % 2 == 0 && *width <= last)
    else {
        exit_trap(
            &format!("tensor rope dim {dim} must be even and within the last-axis extent {last}"),
            TrapKind::ProgramLogic,
        );
    };
    if cells.is_empty() {
        exit_trap(
            "tensor rope requires non-empty tensor",
            TrapKind::ProgramLogic,
        );
    }
    let batch = cells.len() / last;
    let peer = row_peer(arena, table, "tensor rope table layout is invalid");
    let half = width / 2;
    let expected = [
        i64::try_from(batch).unwrap_or(0),
        i64::try_from(half).unwrap_or(0),
        3,
    ];
    if peer.shape != expected {
        exit_trap(
            &format!(
                "tensor rope table shape {:?} must be {expected:?}",
                peer.shape
            ),
            TrapKind::ProgramLogic,
        );
    }
    let peer_numbers = row_numbers_from_raw(peer.kind, &peer.cells);
    let numbers = unsafe { host(arena) }.get(handle).logical_row_numbers();
    let mut output: Vec<u64> = cells.to_vec();
    for row in 0..batch {
        let base = row * last;
        for k in 0..half {
            let entry = (row * half + k) * 3;
            let cosine = peer_numbers[entry + 1];
            let sine = peer_numbers[entry + 2];
            let (first, second) = if half_split {
                (base + k, base + k + half)
            } else {
                (base + 2 * k, base + 2 * k + 1)
            };
            let x0 = numbers[first];
            let x1 = numbers[second];
            output[first] = row_store_float(kind, x0 * cosine - x1 * sine);
            output[second] = row_store_float(kind, x0 * sine + x1 * cosine);
        }
    }
    row_register(arena, alloc, kind, shape, output, &[handle, table])
}

/// Sum one axis of a rank-two floating tensor, retaining the result element
/// kind, in the bridge's accumulation order. An empty tensor reads no element,
/// so it keeps the vacuous positive-zero sums instead of the element
/// rejection, as the empty-input reductions do.
// WHY: arena, region, kind, shape, cells, axis, result code and handle arrive
// as the dispatcher's explicit slots, as in every row operation here.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]
fn row_sum_axis(
    arena: *const Arena,
    alloc: RegionAllocator,
    kind: DenseKind,
    shape: &[i64],
    cell_len: usize,
    axis: i64,
    result_code: i64,
    handle: i64,
) -> i64 {
    // Empty cells cannot violate the float requirement: the sums below never
    // read one, so they stay at their positive-zero start (the reductions'
    // empty-input behavior) and only nonempty input traps here.
    if cell_len != 0 && !matches!(kind, DenseKind::F32 | DenseKind::F64) {
        exit_trap(
            "tensor sum_axis requires f32 or f64 elements",
            TrapKind::ProgramLogic,
        );
    }
    let result_kind = match result_code {
        0 => DenseKind::F32,
        1 => DenseKind::F64,
        _ => exit_trap(
            "tensor sum_axis result requires f32 or f64 elements",
            TrapKind::ProgramLogic,
        ),
    };
    let [rows_extent, columns_extent] = shape else {
        exit_trap(
            "tensor sum_axis requires a rank-2 tensor",
            TrapKind::ProgramLogic,
        );
    };
    let rows = usize::try_from(*rows_extent)
        .unwrap_or_else(|_| exit_trap("tensor sum_axis shape", TrapKind::ProgramLogic));
    let columns = usize::try_from(*columns_extent)
        .unwrap_or_else(|_| exit_trap("tensor sum_axis shape", TrapKind::ProgramLogic));
    if rows.checked_mul(columns) != Some(cell_len) {
        exit_trap("tensor sum_axis layout is invalid", TrapKind::ProgramLogic);
    }
    if !matches!(axis, 0 | 1) {
        exit_trap("tensor sum_axis axis out of range", TrapKind::ProgramLogic);
    }
    let numbers = if cell_len == 0 {
        Vec::new()
    } else {
        unsafe { host(arena) }.get(handle).logical_row_numbers()
    };
    let (result, output_shape) = match axis {
        0 => {
            let mut result = Vec::with_capacity(columns);
            for column in 0..columns {
                let mut sum = 0.0;
                for row in 0..rows {
                    sum += numbers[row * columns + column];
                }
                result.push(sum);
            }
            (result, [i64::try_from(columns).unwrap_or(i64::MAX)])
        }
        1 => {
            let mut result = Vec::with_capacity(rows);
            for row in 0..rows {
                let start = row * columns;
                let mut sum = 0.0;
                for cell in &numbers[start..start + columns] {
                    sum += *cell;
                }
                result.push(sum);
            }
            (result, [i64::try_from(rows).unwrap_or(i64::MAX)])
        }
        _ => exit_trap("tensor sum_axis axis out of range", TrapKind::ProgramLogic),
    };
    let stored: Vec<u64> = result
        .iter()
        .map(|value| row_store_float(result_kind, *value))
        .collect();
    row_register(arena, alloc, result_kind, &output_shape, stored, &[handle])
}

/// Row operations on the AOT object route: the archive-side port of the JIT
/// bridge's `tensor_rows` (`crates/faber/src/package/clif_tensor_rows.rs`),
/// with the same operation codes, accumulation order, and failure texts so the
/// two hosts cannot drift. Ops: 0 softmax, 1 causal softmax, 2 RMS norm, 3
/// layer norm, 4 cross entropy (binary64 bits), 5 Euclidean norm (binary64
/// bits), 6 row gather (`gamma` is the id tensor), 7 and 8 rotary embedding of
/// consecutive and half-split pairs (`axis` is the rotated width, `gamma` the
/// cosine/sine table), 9 sum axis (`beta` is the result element kind code).
///
/// # Safety
///
/// `arena` is live and tensor handles belong to the installed bridge.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_lines)] // one dispatch over the row operations
#[allow(clippy::cast_precision_loss)] // binary64 row math mirrors the bridge
pub unsafe extern "C" fn __faber_clif_v1_tensor_rows(
    arena: *const Arena,
    handle: i64,
    operation: i64,
    axis: i64,
    epsilon: f64,
    gamma: i64,
    beta: i64,
) -> i64 {
    let (kind, shape, cells, logical_len, alloc) = {
        let source = unsafe { host(arena) }.get(handle);
        if source.lanes.is_some() {
            exit_trap("tensor row layout is invalid", TrapKind::ProgramLogic);
        }
        (
            source.kind(),
            source.shape.iter().copied().collect::<Vec<_>>(),
            if matches!(operation, 6..=8) {
                source.logical_raw_vec()
            } else {
                Vec::new()
            },
            source.logical_len(),
            source.allocator(),
        )
    };
    match operation {
        // A norm over an empty tensor is zero and a gather may select no rows,
        // so they take their own shapes before the positive-extent requirement
        // of the row operations.
        5 => {
            if logical_len == 0 {
                return 0.0_f64.to_bits() as i64;
            }
            let numbers = unsafe { host(arena) }.get(handle).logical_row_numbers();
            return row_norm(&numbers);
        }
        6 => return row_gather(arena, alloc, kind, &shape, &cells, gamma, handle),
        7 | 8 => {
            return row_rope(
                arena,
                alloc,
                kind,
                &shape,
                &cells,
                operation == 8,
                axis,
                gamma,
                handle,
            );
        }
        9 => return row_sum_axis(arena, alloc, kind, &shape, logical_len, axis, beta, handle),
        0..=4 => {}
        _ => exit_trap("tensor row operation code", TrapKind::ProgramLogic),
    }
    if shape.is_empty() || shape.iter().any(|extent| *extent <= 0) {
        exit_trap(
            "tensor row operation requires positive dimensions",
            TrapKind::ProgramLogic,
        );
    }
    let columns = usize::try_from(shape[shape.len() - 1])
        .unwrap_or_else(|_| exit_trap("tensor row extent is invalid", TrapKind::ProgramLogic));
    let mut numbers = unsafe { host(arena) }.get(handle).logical_row_numbers();
    let rows = numbers.len() / columns;
    match operation {
        0 | 1 => {
            if operation == 1 && !(2..=4).contains(&shape.len()) {
                exit_trap(
                    "tensor causal masked softmax requires a rank-2 to rank-4 tensor",
                    TrapKind::ProgramLogic,
                );
            }
            let matrix_rows = if operation == 1 {
                usize::try_from(shape[shape.len() - 2]).unwrap_or_else(|_| {
                    exit_trap("tensor row extent is invalid", TrapKind::ProgramLogic)
                })
            } else {
                rows
            };
            for (index, row) in numbers.chunks_exact_mut(columns).enumerate() {
                let visible = if operation == 1 {
                    (index % matrix_rows + 1).min(columns)
                } else {
                    columns
                };
                row_softmax(&mut row[..visible]);
                row[visible..].fill(0.0);
            }
        }
        2 | 3 => {
            if shape.len() > 2 || usize::try_from(axis).ok() != Some(shape.len() - 1) {
                exit_trap(
                    "tensor normalization requires a rank-1 or rank-2 last axis",
                    TrapKind::ProgramLogic,
                );
            }
            let affine = |peer: Option<RowPeer>| -> Option<Vec<f64>> {
                let peer = peer?;
                if peer.shape != [shape[shape.len() - 1]] {
                    exit_trap(
                        "tensor normalization affine shape mismatch",
                        TrapKind::ProgramLogic,
                    );
                }
                Some(row_numbers_from_raw(peer.kind, &peer.cells))
            };
            let gamma_cell =
                (gamma != 0).then(|| row_peer(arena, gamma, "tensor row peer layout is invalid"));
            let beta_cell =
                (beta != 0).then(|| row_peer(arena, beta, "tensor row peer layout is invalid"));
            let gamma = affine(gamma_cell);
            let beta = affine(beta_cell);
            if operation == 2 && gamma.is_none() {
                exit_trap("tensor rms_norm requires gamma", TrapKind::ProgramLogic);
            }
            for row in numbers.chunks_exact_mut(columns) {
                let mean = if operation == 3 {
                    row.iter().sum::<f64>() / columns as f64
                } else {
                    0.0
                };
                let mut squares = 0.0;
                for value in row.iter() {
                    let centered = *value - mean;
                    squares += centered * centered;
                }
                // RMS deliberately rounds the mean and inverse root in binary32.
                let scale = if operation == 2 {
                    f64::from(1.0_f32 / ((squares / columns as f64) as f32 + epsilon as f32).sqrt())
                } else {
                    1.0 / (squares / columns as f64 + epsilon).sqrt()
                };
                for (column, value) in row.iter_mut().enumerate() {
                    let mut normalized = (*value - mean) * scale;
                    if let Some(gamma) = &gamma {
                        normalized *= gamma[column];
                    }
                    if let Some(beta) = &beta {
                        normalized += beta[column];
                    }
                    *value = normalized;
                }
            }
        }
        4 => {
            if shape.len() > 2 {
                exit_trap(
                    "tensor crux_entropia requires rank-1 or rank-2 tensor",
                    TrapKind::ProgramLogic,
                );
            }
            let targets = row_peer(arena, gamma, "tensor row peer layout is invalid");
            if targets.shape != shape {
                exit_trap(
                    "tensor crux_entropia shape mismatch",
                    TrapKind::ProgramLogic,
                );
            }
            let targets = row_numbers_from_raw(targets.kind, &targets.cells);
            let mut loss = 0.0;
            let mut unscaled = 0.0_f64;
            for (row, target) in numbers
                .chunks_exact_mut(columns)
                .zip(targets.chunks_exact(columns))
            {
                let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                // Keep small tails when the largest probability is close to one.
                let mut skipped_max = false;
                let tail = row.iter().fold(0.0_f64, |sum, value| {
                    if max.is_finite() && !skipped_max && *value == max {
                        skipped_max = true;
                        sum
                    } else {
                        sum + (value - max).exp()
                    }
                });
                let log_sum = tail.ln_1p();
                for (value, expected) in row.iter().zip(target) {
                    if *expected != 0.0 {
                        let batch = rows as f64;
                        let distance = max - value;
                        // A finite weighted distance may have an overflowing
                        // unweighted difference (opposite f64 extremes).
                        if distance.is_infinite() {
                            loss += expected * (max / batch) - expected * (value / batch)
                                + expected * (log_sum / batch);
                        } else {
                            for term in [expected * distance, expected * log_sum] {
                                if (unscaled + term).is_infinite() && term.is_finite() {
                                    loss += unscaled / batch;
                                    unscaled = 0.0;
                                }
                                unscaled += term;
                            }
                        }
                    }
                }
            }
            loss += unscaled / rows as f64;
            return i64::from_ne_bytes(loss.to_bits().to_ne_bytes());
        }
        _ => exit_trap("tensor row operation code", TrapKind::ProgramLogic),
    }
    let stored: Vec<u64> = numbers
        .iter()
        .map(|value| row_store_float(kind, *value))
        .collect();
    row_register(
        arena,
        alloc,
        kind,
        &shape,
        stored,
        &row_roots(handle, operation, gamma, beta),
    )
}
